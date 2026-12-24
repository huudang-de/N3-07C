"""G4 — Đánh giá Lớp B: bộ chấm chính thức nuScenes `DetectionEval`, AP theo lát cắt và tổng hợp 3 seed.

Chức năng chính:
- Xuất tệp nộp định dạng nuScenes và chạy `DetectionEval` tính `mAP`, `NDS`, AP 10 lớp và 5 lớp ít.
- Tính AP theo khoảng cách tâm BEV (4 ngưỡng chuẩn nuScenes `0.5, 1.0, 2.0, 4.0 m`) cho các lát cắt
  `all`, `dist_0_20`, `dist_20_40`, `dist_40_plus`, `rain`, `night`, `rain_or_night`, `crowded`.
- Tổng hợp `mean ± std` qua nhiều seed và kiểm định quy tắc BR-06 (`Δ > std` so với `A_plus`).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.training.nuscenes_loader import (
    CLASS_TO_IDX,
    NUSCENES_DETECTION_MAP,
    NuScenesLidarDataset,
    collate_lidar_batch,
    lidar_preds_to_nuscenes_global,
)
from src.training.pointpillars import DETECTION_CLASSES, PointPillarsCenterNet

NUSCENES_DIST_THRESHOLDS: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
RARE_5_CLASSES: Tuple[str, ...] = ("construction_vehicle", "bicycle", "motorcycle", "trailer", "bus")


def _ap_at_dist_threshold(
    gt_by_frame: Dict[str, np.ndarray],
    preds: List[Tuple[str, float, float, float]],
    dist_thr: float,
) -> float:
    """Compute nuScenes-style BEV center-distance AP at a single distance threshold.

    gt_by_frame: {sample_token: array of shape (M, 2) with (x, y)}
    preds: list of (sample_token, score, x, y) sorted descending by score
    """
    n_gt = sum(arr.shape[0] for arr in gt_by_frame.values())
    if n_gt == 0:
        return float("nan")
    if not preds:
        return 0.0

    matched = {tok: np.zeros(arr.shape[0], dtype=bool) for tok, arr in gt_by_frame.items()}
    tp = np.zeros(len(preds), dtype=np.float64)
    fp = np.zeros(len(preds), dtype=np.float64)

    for i, (tok, _sc, px, py) in enumerate(preds):
        gt_xy = gt_by_frame.get(tok)
        if gt_xy is None or gt_xy.shape[0] == 0:
            fp[i] = 1.0
            continue
        dists = np.hypot(gt_xy[:, 0] - px, gt_xy[:, 1] - py)
        best_j = int(np.argmin(dists))
        if dists[best_j] <= dist_thr and not matched[tok][best_j]:
            matched[tok][best_j] = True
            tp[i] = 1.0
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(n_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Exact 101-point right-continuous precision-recall envelope interpolation
    mpre = prec.copy()
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    recall_grid = np.linspace(0.0, 1.0, 101)
    idxs = np.searchsorted(rec, recall_grid, side="left")
    ap_vals = np.where(idxs < len(mpre), mpre[np.minimum(idxs, len(mpre) - 1)], 0.0)
    return float(np.mean(ap_vals))


def compute_sliced_bev_ap(
    gt_records: pd.DataFrame,
    pred_records: pd.DataFrame,
    slice_tokens: Dict[str, Set[str]],
    classes: Sequence[str] = DETECTION_CLASSES,
    rare_classes: Sequence[str] = RARE_5_CLASSES,
    distance_slices: Sequence[Tuple[str, float, float]] = (
        ("dist_0_20", 0.0, 20.0),
        ("dist_20_40", 20.0, 40.0),
        ("dist_40_plus", 40.0, 200.0),
    ),
) -> pd.DataFrame:
    """Tính AP khoảng cách tâm BEV chuẩn nuScenes trên các lát cắt điều kiện và khoảng cách.

    Args:
        gt_records: Bảng hộp nhãn trên tập `val` gồm cột `sample_token`, `class_name`, `x`, `y`, `distance_m`.
        pred_records: Bảng hộp dự đoán trên `val` gồm cột `sample_token`, `class_name`, `score`, `x`, `y`, `distance_m`.
        slice_tokens: Từ điển ánh xạ tên lát cắt điều kiện (`all`, `rain`, `night`, `crowded`) sang tập `sample_token`.
        classes: Danh sách lớp cần tính AP.
        rare_classes: Nhóm 5 lớp ít trong 10 lớp chuẩn để tính trung bình `RARE_5`.
        distance_slices: Các dải khoảng cách `(tên_lát_cắt, d_min, d_max)`.

    Returns:
        Bảng gồm 3 cột `slice`, `class_name`, `ap`.
    """
    rows: List[Dict[str, Any]] = []

    def _eval_subset(slice_name: str, gt_sub: pd.DataFrame, pred_sub: pd.DataFrame) -> None:
        class_aps: Dict[str, float] = {}
        for cls in classes:
            g_c = gt_sub[gt_sub["class_name"] == cls]
            if len(g_c) == 0:
                continue
            gt_by_frame = {
                tok: grp[["x", "y"]].to_numpy(dtype=np.float64) for tok, grp in g_c.groupby("sample_token")
            }
            p_c = pred_sub[pred_sub["class_name"] == cls].sort_values("score", ascending=False)
            p_list = [
                (r.sample_token, float(r.score), float(r.x), float(r.y)) for r in p_c.itertuples(index=False)
            ]
            aps = [_ap_at_dist_threshold(gt_by_frame, p_list, thr) for thr in NUSCENES_DIST_THRESHOLDS]
            ap_mean = float(np.nanmean(aps))
            class_aps[cls] = ap_mean
            rows.append({"slice": slice_name, "class_name": cls, "ap": round(ap_mean, 4)})

        if class_aps:
            m_all = float(np.mean(list(class_aps.values())))
            rows.append({"slice": slice_name, "class_name": "ALL", "ap": round(m_all, 4)})
            rare_vals = [class_aps[c] for c in rare_classes if c in class_aps]
            if rare_vals:
                rows.append({"slice": slice_name, "class_name": "RARE_5", "ap": round(float(np.mean(rare_vals)), 4)})

    # 1) Frame-based slices (all, rain, night, crowded)
    for sl_name, toks in slice_tokens.items():
        if not toks:
            continue
        _eval_subset(
            sl_name,
            gt_records[gt_records["sample_token"].isin(toks)],
            pred_records[pred_records["sample_token"].isin(toks)],
        )

    # 2) Distance-based slices (filtered by object radial distance from ego/LiDAR)
    all_toks = slice_tokens.get("all", set(gt_records["sample_token"].unique()))
    gt_all = gt_records[gt_records["sample_token"].isin(all_toks)]
    pred_all = pred_records[pred_records["sample_token"].isin(all_toks)]
    for sl_name, d_lo, d_hi in distance_slices:
        g_d = gt_all[(gt_all["distance_m"] >= d_lo) & (gt_all["distance_m"] < d_hi)]
        p_d = pred_all[(pred_all["distance_m"] >= d_lo) & (pred_all["distance_m"] < d_hi)]
        if len(g_d) > 0:
            _eval_subset(sl_name, g_d, p_d)

    return pd.DataFrame(rows, columns=["slice", "class_name", "ap"])


@torch.no_grad()
def evaluate_checkpoint_on_val(
    nusc,
    dataroot: Path,
    version: str,
    val_tokens: Sequence[str],
    gt_tag: pd.DataFrame,
    ckpt_path: Path,
    model_run_id: str,
    branch: str,
    seed: int,
    out_dir: Path,
    score_thr: float = 0.15,
    max_per_frame: int = 100,
    batch_size: int = 8,
    num_workers: int = 2,
    run_official_eval: bool = True,
) -> pd.DataFrame:
    """Đánh giá một checkpoint `PointPillarsCenterNet` trên tập `val` chính thức và các lát cắt.

    Args:
        nusc: Đối tượng `NuScenes` đã nạp.
        dataroot: Thư mục gốc dữ liệu nuScenes.
        version: Phiên bản nuScenes (`v1.0-mini` hoặc `v1.0-trainval`).
        val_tokens: Danh sách `sample_token` của tập `val`.
        gt_tag: Bảng `GT_TAG` dùng phân nhóm điều kiện `rain`, `night`, `crowded` trên `val`.
        ckpt_path: Đường dẫn tệp trọng số `.pth`.
        model_run_id: Mã định danh lượt chạy.
        branch: Tên nhánh thực nghiệm (`A`, `A_plus`, `B`, `C`).
        seed: Hạt giống ngẫu nhiên của lượt chạy.
        out_dir: Thư mục lưu `nuscenes_val_submission.json` và `eval_result.parquet`.
        score_thr: Ngưỡng điểm tối thiểu khi giải mã dự đoán để chấm AP.
        batch_size: Kích thước lô suy luận.
        num_workers: Số luồng đọc dữ liệu.
        run_official_eval: Bật/tắt bộ chấm chính thức `DetectionEval` của `nuscenes-devkit`.

    Returns:
        Bảng `EVAL_RESULT` chứa `ap`, `map`, `nds` theo từng lát cắt và lớp.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = PointPillarsCenterNet().to(device).eval()
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    ds = NuScenesLidarDataset(nusc, dataroot, sample_tokens=val_tokens, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_lidar_batch)

    submission_results: Dict[str, List[Dict[str, Any]]] = {}
    gt_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []

    for batch in loader:
        with torch.amp.autocast("cuda", enabled=use_amp):
            raw = model(batch["points"])
        decoded = model.decode(raw, score_thr=score_thr, max_per_frame=max_per_frame)

        for tok, gt_b, gt_l, dec in zip(batch["tokens"], batch["gt_boxes"], batch["gt_labels"], decoded):
            gb = gt_b.numpy()
            gl = gt_l.numpy()
            for b, lbl in zip(gb, gl):
                gt_rows.append(
                    {
                        "sample_token": tok,
                        "class_name": DETECTION_CLASSES[int(lbl)],
                        "x": float(b[0]),
                        "y": float(b[1]),
                        "distance_m": float(math.hypot(float(b[0]), float(b[1]))),
                    }
                )

            pb = dec["boxes"].cpu().numpy()
            ps = dec["scores"].cpu().numpy()
            pl = dec["labels"].cpu().numpy()
            for b, sc, lbl in zip(pb, ps, pl):
                pred_rows.append(
                    {
                        "sample_token": tok,
                        "class_name": DETECTION_CLASSES[int(lbl)],
                        "score": float(sc),
                        "x": float(b[0]),
                        "y": float(b[1]),
                        "distance_m": float(math.hypot(float(b[0]), float(b[1]))),
                    }
                )
            submission_results[tok] = lidar_preds_to_nuscenes_global(nusc, tok, pb, ps, pl)

    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path = out_dir / "nuscenes_val_submission.json"
    with open(sub_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": {
                    "use_camera": False,
                    "use_lidar": True,
                    "use_radar": False,
                    "use_map": False,
                    "use_external": False,
                },
                "results": submission_results,
            },
            f,
        )

    # Giải phóng RAM/VRAM ngay trước khi gọi DetectionEval để tránh OOM trên Colab 12.7 GB
    del submission_results, model, ckpt, loader, ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 1) Official nuScenes DetectionEval (mAP + NDS + 10 class APs)
    official_rows: List[Dict[str, Any]] = []
    official_map = float("nan")
    official_nds = float("nan")
    if run_official_eval:
        try:
            from nuscenes.eval.detection.config import config_factory
            from nuscenes.eval.detection.evaluate import DetectionEval

            eval_set = "mini_val" if version == "v1.0-mini" else "val"
            eval_cfg = config_factory("detection_cvpr_2019")
            nusc_eval = DetectionEval(
                nusc,
                config=eval_cfg,
                result_path=str(sub_path),
                eval_set=eval_set,
                output_dir=str(out_dir / "official_eval"),
                verbose=False,
            )
            metrics_summary, _ = nusc_eval.main(render_curves=False)
            official_map = float(metrics_summary["mean_ap"])
            official_nds = float(metrics_summary["nd_score"])
            mean_dist_aps = metrics_summary.get("mean_dist_aps", {})
            for cls_name, ap_val in mean_dist_aps.items():
                official_rows.append(
                    {"slice": "official_val", "class_name": cls_name, "ap": round(float(ap_val), 4), "map": float("nan"), "nds": float("nan")}
                )
            rare_official = [float(mean_dist_aps[c]) for c in RARE_5_CLASSES if c in mean_dist_aps and not math.isnan(float(mean_dist_aps[c]))]
            if rare_official:
                official_rows.append(
                    {"slice": "official_val", "class_name": "RARE_5", "ap": round(float(np.mean(rare_official)), 4), "map": float("nan"), "nds": float("nan")}
                )
            official_rows.append(
                {"slice": "official_val", "class_name": "ALL", "ap": round(official_map, 4), "map": round(official_map, 4), "nds": round(official_nds, 4)}
            )
        except Exception as exc:
            print(f"[Warning] Official DetectionEval skipped ({exc}); using sliced BEV AP.")

    # 2) Condition & distance slices on val
    val_set = set(val_tokens)
    val_gt_tag = gt_tag[gt_tag["sample_token"].isin(val_set)] if len(gt_tag) else gt_tag
    rain_toks = set(
        val_gt_tag.loc[
            (val_gt_tag["tag_code"] == "R4_WEATHER_NIGHT") & (val_gt_tag["evidence"].str.contains("rain", case=False, na=False)),
            "sample_token",
        ]
    )
    night_toks = set(
        val_gt_tag.loc[
            (val_gt_tag["tag_code"] == "R4_WEATHER_NIGHT") & (val_gt_tag["evidence"].str.contains("night", case=False, na=False)),
            "sample_token",
        ]
    )
    crowd_toks = set(val_gt_tag.loc[val_gt_tag["tag_code"] == "R3_CROWDED", "sample_token"])

    slice_tokens = {
        "all": val_set,
        "rain": rain_toks,
        "night": night_toks,
        "rain_or_night": rain_toks | night_toks,
        "crowded": crowd_toks,
    }
    gt_df = pd.DataFrame(gt_rows, columns=["sample_token", "class_name", "x", "y", "distance_m"])
    pred_df = pd.DataFrame(pred_rows, columns=["sample_token", "class_name", "score", "x", "y", "distance_m"])
    del gt_rows, pred_rows
    gc.collect()
    sliced_df = compute_sliced_bev_ap(gt_df, pred_df, slice_tokens)
    del gt_df, pred_df
    gc.collect()
    sliced_df["map"] = np.where(sliced_df["class_name"] == "ALL", sliced_df["ap"], np.nan)
    sliced_df["nds"] = np.nan

    all_eval = pd.concat([pd.DataFrame(official_rows), sliced_df], ignore_index=True)
    all_eval["model_run_id"] = model_run_id
    all_eval["branch"] = branch
    all_eval["seed"] = int(seed)
    all_eval = all_eval[["model_run_id", "branch", "seed", "slice", "class_name", "ap", "map", "nds"]]
    all_eval.to_parquet(out_dir / "eval_result.parquet", index=False)
    all_eval.to_csv(out_dir / "eval_result.csv", index=False)
    return all_eval


def aggregate_3seed_results(
    eval_df: pd.DataFrame,
    baseline_branch: str = "A_plus",
) -> pd.DataFrame:
    """Tổng hợp bảng `EVAL_RESULT` qua nhiều seed (`mean ± std`) và kiểm định quy tắc BR-06.

    Args:
        eval_df: Bảng gộp `eval_result.parquet` của tất cả các nhánh và seed.
        baseline_branch: Tên nhánh baseline công bằng để so chênh lệch (mặc định `A_plus`).

    Returns:
        Bảng tổng hợp chứa `ap_mean`, `ap_std`, `nds_mean`, `delta_ap_vs_base` và cờ `significant_ap_gain`.
    """
    grp = (
        eval_df.groupby(["branch", "slice", "class_name"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            ap_mean=("ap", "mean"),
            ap_std=("ap", "std"),
            map_mean=("map", "mean"),
            map_std=("map", "std"),
            nds_mean=("nds", "mean"),
            nds_std=("nds", "std"),
        )
    )
    for col in ("ap_std", "map_std", "nds_std"):
        grp[col] = grp[col].fillna(0.0)

    # Join baseline branch (A_plus) mean & std on (slice, class_name)
    base = grp[grp["branch"] == baseline_branch][["slice", "class_name", "ap_mean", "ap_std", "nds_mean", "nds_std"]].rename(
        columns={"ap_mean": "base_ap_mean", "ap_std": "base_ap_std", "nds_mean": "base_nds_mean", "nds_std": "base_nds_std"}
    )
    out = grp.merge(base, on=["slice", "class_name"], how="left")
    out["delta_ap_vs_base"] = out["ap_mean"] - out["base_ap_mean"]
    out["delta_nds_vs_base"] = out["nds_mean"] - out["base_nds_mean"]
    # BR-06: significant positive gain only when delta > max(std_branch, std_baseline)
    out["significant_ap_gain"] = (out["delta_ap_vs_base"] > 0) & (
        out["delta_ap_vs_base"] > np.maximum(out["ap_std"], out["base_ap_std"].fillna(0.0))
    )
    for col in ("ap_mean", "ap_std", "map_mean", "map_std", "nds_mean", "nds_std", "delta_ap_vs_base", "delta_nds_vs_base"):
        out[col] = out[col].round(4)
    return out
