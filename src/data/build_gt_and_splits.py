"""G1 — Xây dựng `FRAME_META`, phân chia `SPLIT_ASSIGN` theo `scene`, Ground Truth và ghép CODA.

Nguyên tắc chống vòng lặp (BR-04) và chống rò dữ liệu:
- `FRAME_META` chỉ lưu metadata cảm biến/thời gian/địa điểm (không lưu nhãn hay `scene.description`).
- `CLASS_STAT` và các ngưỡng phân vị `P95` (R2, R3) chỉ được ước lượng trên các `scene` thuộc tập `train`.
- `SPLIT_ASSIGN` chia theo từng `scene` để mọi keyframe của cùng 1 `scene` nằm chung một vai trò (`n0`, `calib`, `pool`, `val`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml


def compute_local_hour(timestamp_us: int, location: str) -> int:
    """Chuyển dấu thời gian UTC (micro giây) của nuScenes sang giờ địa phương [0..23].

    Args:
        timestamp_us: Thời điểm ghi nhận tính theo micro giây (UTC).
        location: Tên địa điểm trong bảng `log` (vd `boston-seaport`, `singapore-onenorth`).

    Returns:
        Giờ địa phương dạng số nguyên từ 0 đến 23.
    """
    ts_sec = float(timestamp_us) / 1e6
    dt_utc = datetime.fromtimestamp(ts_sec, tz=timezone.utc)
    loc_low = (location or "").lower()
    try:
        from zoneinfo import ZoneInfo

        if "singapore" in loc_low:
            return dt_utc.astimezone(ZoneInfo("Asia/Singapore")).hour
        if "boston" in loc_low:
            return dt_utc.astimezone(ZoneInfo("America/New_York")).hour
    except Exception:
        pass
    # Safe fixed-offset fallback (nuScenes captures were in summer/autumn: Boston EDT=-4, SG=+8)
    offset_h = 8 if "singapore" in loc_low else (-4 if "boston" in loc_low else 0)
    return (dt_utc + timedelta(hours=offset_h)).hour


def assign_scene_splits(
    scene_df: pd.DataFrame,
    seed: int = 42,
    n0_target_frames: int = 4000,
    calib_scene_ratio: float = 0.10,
) -> pd.DataFrame:
    """Phân chia từng `scene` vào đúng một vai trò (`val`, `n0`, `calib`, `pool`), không trùng lặp.

    Args:
        scene_df: Bảng chứa cột `scene_token`, `scene_name`, `official_split`, `nbr_samples`.
        seed: Hạt giống ngẫu nhiên để đảm bảo tái lập.
        n0_target_frames: Số frame mục tiêu cho tập huấn luyện mô hình base A (`n0`).
        calib_scene_ratio: Tỉ lệ `scene` tập `train` dành riêng cho bước hiệu chỉnh trọng số (`calib`).

    Returns:
        Bản sao `scene_df` được bổ sung cột `role`.
    """
    out = scene_df.copy()
    out["role"] = "val"

    train_mask = out["official_split"] == "train"
    train_indices = out.index[train_mask].to_numpy()
    if len(train_indices) == 0:
        return out

    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_indices)

    total_train_frames = int(out.loc[perm, "nbr_samples"].sum())
    n_train_scenes = len(perm)

    # Graceful scaling when running on v1.0-mini (< n0_target_frames)
    if total_train_frames <= n0_target_frames and n_train_scenes >= 3:
        eff_n0_target = max(1, int(round(total_train_frames * 0.50)))
    else:
        eff_n0_target = n0_target_frames

    n_calib_scenes = max(1, int(round(calib_scene_ratio * n_train_scenes))) if n_train_scenes >= 3 else 0

    n0_idx: List[int] = []
    acc_frames = 0
    cursor = 0
    while cursor < n_train_scenes and acc_frames < eff_n0_target:
        # Leave at least (n_calib_scenes + 1) scenes for calib and pool when possible
        if n_train_scenes - cursor <= n_calib_scenes + 1 and len(n0_idx) > 0:
            break
        idx = int(perm[cursor])
        n0_idx.append(idx)
        acc_frames += int(out.at[idx, "nbr_samples"])
        cursor += 1

    calib_end = min(n_train_scenes - (1 if n_train_scenes - cursor > n_calib_scenes else 0), cursor + n_calib_scenes)
    calib_idx = [int(i) for i in perm[cursor:calib_end]]
    pool_idx = [int(i) for i in perm[calib_end:]]

    out.loc[n0_idx, "role"] = "n0"
    out.loc[calib_idx, "role"] = "calib"
    out.loc[pool_idx, "role"] = "pool"
    return out


def build_gt_tables(
    frame_meta: pd.DataFrame,
    split_assign: pd.DataFrame,
    scene_desc_map: Dict[str, str],
    raw_objects: pd.DataFrame,
    gt_cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Sinh các bảng Ground Truth (`CLASS_STAT`, `OBJECT_GT`, `GT_TAG`) và thống kê EDA.

    Mọi ngưỡng thống kê (tần suất lớp R1, phân vị P95 của R2 và R3) chỉ được tính trên
    tập `train` chính thức để tránh rò thông tin từ `val`.

    Args:
        frame_meta: Bảng `FRAME_META` của toàn bộ keyframe.
        split_assign: Bảng `SPLIT_ASSIGN` phân vai trò từng frame.
        scene_desc_map: Ánh xạ `scene_token -> scene.description` (chỉ dùng cho R4).
        raw_objects: Bảng annotation thô của toàn bộ keyframe.
        gt_cfg: Cấu hình ngưỡng `ground_truth` từ `config.yaml`.

    Returns:
        Bộ 4 giá trị `(class_stat, object_gt, gt_tag, summary)`.
    """
    lt3d_few = set(gt_cfg.get("r1_lt3d_few_classes", []))
    r1_thr = float(gt_cfg.get("r1_freq_threshold", 0.0025))
    r2_dist = float(gt_cfg.get("r2_min_distance_m", 40.0))
    r2_min_pts = int(gt_cfg.get("r2_min_lidar_pts", 1))
    r2_max_pts = int(gt_cfg.get("r2_max_lidar_pts", 5))
    r2_pct = float(gt_cfg.get("r2_frame_count_percentile", 95))
    r3_pct = float(gt_cfg.get("r3_object_count_percentile", 95))
    r4_kw = [str(k).lower() for k in gt_cfg.get("r4_keywords", ["rain", "night"])]
    r4_patterns = [(kw, re.compile(rf"\b{re.escape(kw)}\w*\b")) for kw in r4_kw]

    train_tokens = set(split_assign.loc[split_assign["official_split"] == "train", "sample_token"])

    # 1) CLASS_STAT computed strictly on train annotations
    train_objs = raw_objects[raw_objects["sample_token"].isin(train_tokens)]
    total_train_anns = max(1, len(train_objs))
    all_cats = sorted(set(raw_objects["category_name"].unique()) | lt3d_few)
    counts = train_objs["category_name"].value_counts().to_dict()

    stat_rows = []
    for cat in all_cats:
        n_ann = int(counts.get(cat, 0))
        freq = n_ann / total_train_anns
        in_few = cat in lt3d_few
        is_rare = in_few or (n_ann > 0 and freq < r1_thr)
        stat_rows.append(
            {
                "category_name": cat,
                "n_annotations": n_ann,
                "freq_ratio": freq,
                "is_lt3d_few": in_few,
                "is_rare": is_rare,
            }
        )
    class_stat = pd.DataFrame(stat_rows).sort_values("n_annotations", ascending=False).reset_index(drop=True)
    rare_cats = set(class_stat.loc[class_stat["is_rare"], "category_name"])
    freq_map = dict(zip(class_stat["category_name"], class_stat["freq_ratio"]))

    # 2) OBJECT_GT
    object_gt = raw_objects.copy()
    if len(object_gt) > 0:
        object_gt["is_rare_class"] = object_gt["category_name"].isin(rare_cats)
        object_gt["is_far_sparse"] = (
            (object_gt["distance_m"] > r2_dist)
            & (object_gt["num_lidar_pts"] >= r2_min_pts)
            & (object_gt["num_lidar_pts"] <= r2_max_pts)
        )
    else:
        object_gt["is_rare_class"] = pd.Series(dtype=bool)
        object_gt["is_far_sparse"] = pd.Series(dtype=bool)

    # 3) Per-frame aggregates for R1, R2, R3, R4 (thresholds fit strictly on train)
    obj_counts = object_gt.groupby("sample_token").size().to_dict() if len(object_gt) else {}
    train_counts = np.array([obj_counts.get(t, 0) for t in train_tokens], dtype=np.float64)
    p95_crowd = float(np.percentile(train_counts, r3_pct)) if len(train_counts) else 0.0
    sorted_train_counts = np.sort(train_counts) if len(train_counts) else np.array([0.0])

    fs_counts = (
        object_gt[object_gt["is_far_sparse"]].groupby("sample_token").size().to_dict() if len(object_gt) else {}
    )
    train_fs_counts = np.array([fs_counts.get(t, 0) for t in train_tokens], dtype=np.float64)
    p95_fs = float(np.percentile(train_fs_counts, r2_pct)) if len(train_fs_counts) else 1.0
    p95_fs_thr = max(1.0, p95_fs)
    sorted_train_fs = np.sort(train_fs_counts) if len(train_fs_counts) else np.array([0.0])

    rare_grouped = (
        object_gt[object_gt["is_rare_class"]].groupby("sample_token")["category_name"].apply(list).to_dict()
        if len(object_gt)
        else {}
    )

    tag_rows: List[Dict[str, Any]] = []
    for row in frame_meta.itertuples(index=False):
        tok = row.sample_token
        sc_tok = row.scene_token

        # R1: Rare class
        r_cats = rare_grouped.get(tok, [])
        if r_cats:
            cnt_map: Dict[str, int] = {}
            for c in r_cats:
                cnt_map[c] = cnt_map.get(c, 0) + 1
            strength = max(max(0.1, 1.0 - min(1.0, freq_map.get(c, 0.0) / max(r1_thr, 1e-6))) for c in cnt_map)
            ev = ", ".join(f"{k} x{v}" for k, v in sorted(cnt_map.items()))
            tag_rows.append({"sample_token": tok, "tag_code": "R1_RARE_CLASS", "strength": float(strength), "evidence": ev})

        # R2: Far & sparse (visible in LiDAR: r2_min_pts <= pts <= r2_max_pts, count >= P95 on train)
        n_fs = int(fs_counts.get(tok, 0))
        if n_fs >= p95_fs_thr:
            pct_fs = float(np.searchsorted(sorted_train_fs, n_fs, side="right") / max(1, len(sorted_train_fs)))
            tag_rows.append(
                {
                    "sample_token": tok,
                    "tag_code": "R2_FAR_SPARSE",
                    "strength": min(1.0, max(0.5, pct_fs)),
                    "evidence": f"{n_fs} obj >{r2_dist:.0f}m ({r2_min_pts}-{r2_max_pts}pts, >= P{int(r2_pct)}={p95_fs_thr:.1f})",
                }
            )

        # R3: Crowded
        n_obj = int(obj_counts.get(tok, 0))
        if n_obj >= p95_crowd and n_obj > 0:
            pct_rank = float(np.searchsorted(sorted_train_counts, n_obj, side="right") / max(1, len(sorted_train_counts)))
            tag_rows.append(
                {
                    "sample_token": tok,
                    "tag_code": "R3_CROWDED",
                    "strength": min(1.0, max(0.5, pct_rank)),
                    "evidence": f"{n_obj} objects (>= P{int(r3_pct)}={p95_crowd:.1f})",
                }
            )

        # R4: Rain / night from scene.description (word-boundary regex to avoid matching 'train'/'drain')
        desc = (scene_desc_map.get(sc_tok) or "").lower()
        hits = [kw for kw, pat in r4_patterns if pat.search(desc)]
        if hits:
            strength = 1.0 if len(hits) >= 2 else 0.7
            tag_rows.append(
                {
                    "sample_token": tok,
                    "tag_code": "R4_WEATHER_NIGHT",
                    "strength": strength,
                    "evidence": ", ".join(hits),
                }
            )

    gt_tag = pd.DataFrame(tag_rows, columns=["sample_token", "tag_code", "strength", "evidence"])

    # Summary stats for EDA & Gate G1
    rare_tokens = set(gt_tag["sample_token"].unique()) if len(gt_tag) else set()
    role_stats = {}
    for role, grp in split_assign.groupby("role"):
        toks = set(grp["sample_token"])
        role_stats[str(role)] = {
            "n_scenes": int(grp["scene_token"].nunique()),
            "n_frames": int(len(toks)),
            "n_rare_gt_frames": int(len(toks & rare_tokens)),
            "rare_ratio": round(len(toks & rare_tokens) / max(1, len(toks)), 4),
        }

    tag_counts = gt_tag["tag_code"].value_counts().to_dict() if len(gt_tag) else {}
    summary = {
        "n_frames_total": int(len(frame_meta)),
        "n_rare_gt_total": int(len(rare_tokens)),
        "rare_gt_ratio_total": round(len(rare_tokens) / max(1, len(frame_meta)), 4),
        "p95_crowd_threshold_train": round(p95_crowd, 2),
        "p95_far_sparse_threshold_train": round(p95_fs_thr, 2),
        "n_rare_classes": int(len(rare_cats)),
        "rare_classes": sorted(rare_cats),
        "tag_counts": {k: int(v) for k, v in tag_counts.items()},
        "roles": role_stats,
    }
    return class_stat, object_gt, gt_tag, summary


def match_coda_annotations(
    frame_meta: pd.DataFrame,
    coda_dir: Path,
    cam_sd_to_sample: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Ghép bộ chú thích CODA Base (`nuscenes_indices.json` + `corner_case.json`) về `sample_token`.

    Args:
        frame_meta: Bảng `FRAME_META` chứa `sample_token` và `cam_front_path`.
        coda_dir: Thư mục chứa các tệp JSON chú thích của CODA.
        cam_sd_to_sample: Ánh xạ tuỳ chọn từ `sample_data_token` của `CAM_FRONT` sang `sample_token`.

    Returns:
        Bảng `CODA_MATCH` gồm các frame khớp được với CODA cùng danh sách lớp corner case.
    """
    cols = ["coda_image_id", "sample_token", "n_corner_objects", "corner_categories", "coda_weather", "coda_period"]
    if not coda_dir.exists():
        return pd.DataFrame(columns=cols)

    valid_tokens = set(frame_meta["sample_token"].tolist())
    sd_map = cam_sd_to_sample or {}
    cam_index: Dict[str, str] = {}
    for row in frame_meta.itertuples(index=False):
        if row.cam_front_path:
            cam_index[Path(row.cam_front_path).name] = row.sample_token

    def _resolve_tok(raw_tok: Any) -> Optional[str]:
        if not isinstance(raw_tok, str):
            return None
        if raw_tok in valid_tokens:
            return raw_tok
        return sd_map.get(raw_tok)

    # Pass 1: Load nuscenes_indices.json mapping {coda_file_name -> sample_token / sample_data_token}
    fname_to_tok: Dict[str, str] = {}
    for jf in sorted(coda_dir.rglob("*.json")):
        low = jf.name.lower()
        if "nuscenes" in low and ("indice" in low or "token" in low):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict):
                for fname, raw_tok in data.items():
                    tok = _resolve_tok(raw_tok)
                    if tok is not None:
                        fname_to_tok[Path(str(fname)).name] = tok

    # Pass 2: Join with COCO-style corner_case.json
    matched_rows: List[Dict[str, Any]] = []
    seen_tokens = set()
    for jf in sorted(coda_dir.rglob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "images" not in data:
            continue
        cat_map = {c["id"]: c.get("name", str(c["id"])) for c in data.get("categories", [])}
        anns_by_img: Dict[Any, List[str]] = {}
        for a in data.get("annotations", []):
            anns_by_img.setdefault(a["image_id"], []).append(cat_map.get(a.get("category_id"), "unknown"))

        for im in data.get("images", []):
            fname = Path(str(im.get("file_name", ""))).name
            tok = (
                _resolve_tok(im.get("sample_token"))
                or fname_to_tok.get(fname)
                or cam_index.get(fname)
            )
            if tok is not None:
                cats = anns_by_img.get(im["id"], [])
                matched_rows.append(
                    {
                        "coda_image_id": f"{jf.stem}:{im['id']}",
                        "sample_token": tok,
                        "n_corner_objects": len(cats),
                        "corner_categories": "|".join(sorted(set(cats))),
                        "coda_weather": str(im.get("weather", "")),
                        "coda_period": str(im.get("period", "")),
                    }
                )
                seen_tokens.add(tok)

    # Fallback if nuscenes_indices.json exists without corner_case.json
    for fname, tok in fname_to_tok.items():
        if tok not in seen_tokens:
            matched_rows.append(
                {
                    "coda_image_id": fname,
                    "sample_token": tok,
                    "n_corner_objects": 1,
                    "corner_categories": "coda_corner_case",
                    "coda_weather": "",
                    "coda_period": "",
                }
            )

    if not matched_rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(matched_rows, columns=cols)
    return df.sort_values("n_corner_objects", ascending=False).drop_duplicates(subset=["sample_token"]).reset_index(drop=True)


def extract_from_nuscenes(nusc, version: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], pd.DataFrame]:
    """Đọc metadata và nhãn 3D từ đối tượng `NuScenes` qua `nuscenes-devkit`.

    Args:
        nusc: Đối tượng `NuScenes` đã khởi tạo.
        version: Phiên bản bộ dữ liệu (`v1.0-mini` hoặc `v1.0-trainval`).

    Returns:
        Bộ 4 giá trị `(frame_meta, scene_df, scene_desc_map, raw_objects)`.
    """
    from nuscenes.utils.splits import create_splits_scenes

    splits = create_splits_scenes()
    if version == "v1.0-mini":
        train_scenes = set(splits["mini_train"])
        val_scenes = set(splits["mini_val"])
    else:
        train_scenes = set(splits["train"])
        val_scenes = set(splits["val"])

    log_loc = {l["token"]: l["location"] for l in nusc.log}
    vis_level = {v["token"]: v["level"] for v in nusc.visibility}

    scene_rows = []
    scene_desc_map: Dict[str, str] = {}
    scene_meta: Dict[str, Tuple[str, str]] = {}
    for sc in nusc.scene:
        name = sc["name"]
        off = "val" if name in val_scenes else ("train" if name in train_scenes else "other")
        loc = log_loc.get(sc["log_token"], "")
        scene_rows.append(
            {
                "scene_token": sc["token"],
                "scene_name": name,
                "official_split": off,
                "nbr_samples": int(sc["nbr_samples"]),
            }
        )
        scene_desc_map[sc["token"]] = sc.get("description", "")
        scene_meta[sc["token"]] = (name, loc)

    scene_df = pd.DataFrame(scene_rows)

    frame_rows = []
    obj_rows = []
    for sample in nusc.sample:
        s_tok = sample["token"]
        sc_tok = sample["scene_token"]
        sc_name, loc = scene_meta[sc_tok]

        sd_lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        ep = nusc.get("ego_pose", sd_lidar["ego_pose_token"])
        ego_x, ego_y = float(ep["translation"][0]), float(ep["translation"][1])

        cam_path = ""
        if "CAM_FRONT" in sample["data"]:
            sd_cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            cam_path = sd_cam["filename"]

        ts = int(sample["timestamp"])
        frame_rows.append(
            {
                "sample_token": s_tok,
                "scene_token": sc_tok,
                "scene_name": sc_name,
                "location": loc,
                "timestamp": ts,
                "local_hour": compute_local_hour(ts, loc),
                "lidar_path": sd_lidar["filename"],
                "cam_front_path": cam_path,
            }
        )

        for ann_tok in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_tok)
            ax, ay = float(ann["translation"][0]), float(ann["translation"][1])
            dist = math.hypot(ax - ego_x, ay - ego_y)
            obj_rows.append(
                {
                    "ann_token": ann_tok,
                    "sample_token": s_tok,
                    "scene_token": sc_tok,
                    "category_name": ann["category_name"],
                    "distance_m": dist,
                    "num_lidar_pts": int(ann["num_lidar_pts"]),
                    "visibility_level": vis_level.get(ann["visibility_token"], ""),
                }
            )

    frame_meta = pd.DataFrame(frame_rows)
    raw_objects = pd.DataFrame(
        obj_rows,
        columns=["ann_token", "sample_token", "scene_token", "category_name", "distance_m", "num_lidar_pts", "visibility_level"],
    )
    return frame_meta, scene_df, scene_desc_map, raw_objects


def run_g1(
    dataroot: Path,
    version: str,
    cfg: Dict[str, Any],
    out_dir: Path,
    coda_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Chạy trọn vòng pipeline G1 và lưu toàn bộ bảng Parquet + danh sách token ra đĩa.

    Args:
        dataroot: Đường dẫn gốc chứa dữ liệu nuScenes.
        version: Phiên bản nuScenes (`v1.0-mini` hoặc `v1.0-trainval`).
        cfg: Từ điển cấu hình nạp từ `src/config.yaml`.
        out_dir: Thư mục lưu các tệp `.parquet` và `tokens_<role>.json`.
        coda_dir: Thư mục chứa tệp JSON CODA (tuỳ chọn).

    Returns:
        Từ điển `summary` tóm tắt thống kê EDA của G1.
    """
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=False)
    frame_meta, scene_df, scene_desc_map, raw_objects = extract_from_nuscenes(nusc, version)

    sp_cfg = cfg["split"]
    scene_splits = assign_scene_splits(
        scene_df,
        seed=int(sp_cfg["seed"]),
        n0_target_frames=int(sp_cfg["n0_target_frames"]),
        calib_scene_ratio=float(sp_cfg["calib_scene_ratio"]),
    )
    split_assign = frame_meta[["sample_token", "scene_token", "scene_name"]].merge(
        scene_splits[["scene_token", "official_split", "role"]], on="scene_token", how="left"
    )

    class_stat, object_gt, gt_tag, summary = build_gt_tables(
        frame_meta, split_assign, scene_desc_map, raw_objects, cfg["ground_truth"]
    )
    cam_sd_to_sample = {
        s["data"]["CAM_FRONT"]: s["token"]
        for s in nusc.sample
        if "CAM_FRONT" in s.get("data", {})
    }
    coda_match = (
        match_coda_annotations(frame_meta, coda_dir, cam_sd_to_sample=cam_sd_to_sample)
        if coda_dir is not None
        else pd.DataFrame(
            columns=["coda_image_id", "sample_token", "n_corner_objects", "corner_categories", "coda_weather", "coda_period"]
        )
    )
    summary["version"] = version
    summary["n_coda_matched_frames"] = int(len(coda_match))

    out_dir.mkdir(parents=True, exist_ok=True)
    frame_meta.to_parquet(out_dir / "frame_meta.parquet", index=False)
    split_assign.to_parquet(out_dir / "split_assign.parquet", index=False)
    class_stat.to_parquet(out_dir / "class_stat.parquet", index=False)
    object_gt.to_parquet(out_dir / "object_gt.parquet", index=False)
    gt_tag.to_parquet(out_dir / "gt_tag.parquet", index=False)
    coda_match.to_parquet(out_dir / "coda_match.parquet", index=False)
    (out_dir / "gt_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export role token lists for convenient training/mining consumption
    for role, grp in split_assign.groupby("role"):
        toks = grp["sample_token"].tolist()
        (out_dir / f"tokens_{role}.json").write_text(json.dumps(toks), encoding="utf-8")

    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Điểm vào CLI chạy pipeline G1 từ dòng lệnh.

    Args:
        argv: Danh sách tham số dòng lệnh tuỳ chọn (mặc định đọc từ `sys.argv`).
    """
    p = argparse.ArgumentParser(description="G1: Build FRAME_META, SPLIT_ASSIGN, GT_TAG, CODA_MATCH")
    p.add_argument("--config", required=True)
    p.add_argument("--dataroot", required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--coda_dir", default=None)
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    summary = run_g1(
        dataroot=Path(args.dataroot),
        version=args.version,
        cfg=cfg,
        out_dir=Path(args.out_dir),
        coda_dir=Path(args.coda_dir) if args.coda_dir else None,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
