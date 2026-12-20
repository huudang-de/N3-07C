"""G5 — Xuất dữ liệu thật từ kết quả Colab (G1–G4) sang JSON cho web demo.

Đọc các bảng Parquet đã sinh trên Google Drive (`tables/`, `runs/`, `mining/`, `reports/`)
và gói gọn thành 2 tệp JSON nhẹ (`frames.json` và `eval_summary.json`) để hiển thị trực tiếp
trên `web/demo.html` (Tab 1 Khám phá, Tab 2 Duyệt mẫu, Tab 3 Lớp A, Tab 4 Lớp B).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

TAG_SHORT = {
    "R1_RARE_CLASS": "R1",
    "R2_FAR_SPARSE": "R2",
    "R3_CROWDED": "R3",
    "R4_WEATHER_NIGHT": "R4",
}


def export_web_frames_json(
    frame_meta: pd.DataFrame,
    gt_tag: pd.DataFrame,
    coda_match: pd.DataFrame,
    frame_signal: pd.DataFrame,
    miner_score: pd.DataFrame,
    predictions: pd.DataFrame,
    object_gt: pd.DataFrame,
    out_path: Path,
    mining_metrics: Optional[pd.DataFrame] = None,
    layer_a_summary: Optional[Dict[str, Any]] = None,
    max_top_frames: int = 200,
    max_baseline_frames: int = 100,
    baseline_seed: int = 99,
) -> Dict[str, Any]:
    """Xuất tệp `frames.json` gọn cho web demo từ kết quả thật của tập `pool`.

    Chỉ đóng gói Top-`max_top_frames` của miner và `max_baseline_frames` mẫu ngẫu nhiên
    của baseline (tránh tạo tệp JSON quá nặng), kèm đầy đủ bảng `mining_metrics` toàn bộ
    tập `pool` để Tab 3 hiển thị chính xác chỉ số Lớp A.

    Args:
        frame_meta: Bảng `FRAME_META` của tập `pool`.
        gt_tag: Bảng `GT_TAG` chứa nhãn hiếm R1–R4.
        coda_match: Bảng `CODA_MATCH` đối chiếu CODA.
        frame_signal: Bảng `FRAME_SIGNAL` từ miner không nhìn nhãn.
        miner_score: Bảng `MINER_SCORE` đã xếp hạng có cột `rank`.
        predictions: Bảng `PREDICTION` chứa box dự đoán của mô hình base A.
        object_gt: Bảng `OBJECT_GT` chứa box nhãn (chỉ dùng hiển thị đối chiếu trên BEV).
        out_path: Đường dẫn tệp `frames.json` đầu ra.
        mining_metrics: Bảng `MINING_METRIC` đã tính trên toàn bộ `pool` (tuỳ chọn).
        layer_a_summary: Từ điển tóm tắt Lớp A (trọng số, `t_review`, thời gian chạy).
        max_top_frames: Số frame Top-K của miner đưa vào `frames.json`.
        max_baseline_frames: Số frame baseline ngẫu nhiên đưa vào `frames.json`.
        baseline_seed: Seed cố định của baseline ngẫu nhiên.

    Returns:
        Từ điển tóm tắt số frame đã xuất và đường dẫn tệp đầu ra.
    """
    ranked = miner_score.sort_values("rank", ascending=True).reset_index(drop=True)
    pool_tokens = ranked["sample_token"].tolist()
    top_tokens = pool_tokens[: min(int(max_top_frames), len(pool_tokens))]

    rng = np.random.default_rng(baseline_seed)
    base_perm = [pool_tokens[int(i)] for i in rng.permutation(len(pool_tokens))]
    base_tokens = base_perm[: min(int(max_baseline_frames), len(base_perm))]
    keep_tokens = list(dict.fromkeys(top_tokens + base_tokens))
    keep_set = set(keep_tokens)

    fm_map = {r.sample_token: r for r in frame_meta[frame_meta["sample_token"].isin(keep_set)].itertuples(index=False)}
    sig_map = {r.sample_token: r for r in frame_signal[frame_signal["sample_token"].isin(keep_set)].itertuples(index=False)}
    sc_map = {r.sample_token: r for r in ranked[ranked["sample_token"].isin(keep_set)].itertuples(index=False)}
    coda_set = set(coda_match["sample_token"].tolist()) if len(coda_match) else set()

    gt_by_tok: Dict[str, Dict[str, str]] = {}
    if len(gt_tag) > 0:
        for r in gt_tag[gt_tag["sample_token"].isin(keep_set)].itertuples(index=False):
            short = TAG_SHORT.get(r.tag_code)
            if short:
                gt_by_tok.setdefault(r.sample_token, {})[short] = str(r.evidence)

    pred_by_tok: Dict[str, List[Dict[str, Any]]] = {}
    if len(predictions) > 0:
        sub_p = predictions[predictions["sample_token"].isin(keep_set)]
        for tok, grp in sub_p.groupby("sample_token"):
            pred_by_tok[str(tok)] = [
                {
                    "cls": str(r.class_name),
                    "score": round(float(r.score), 3),
                    "x": round(float(r.x), 2),
                    "y": round(float(r.y), 2),
                    "w": round(float(r.w), 2),
                    "l": round(float(r.l), 2),
                    "yaw": round(float(r.yaw), 3),
                    "dist": round(float(r.distance_m), 1),
                    "pts": int(r.pts_in_box),
                }
                for r in grp.itertuples(index=False)
            ]

    gt_cnt_by_tok: Dict[str, int] = {}
    if len(object_gt) > 0:
        gt_cnt_by_tok = object_gt[object_gt["sample_token"].isin(keep_set)].groupby("sample_token").size().to_dict()

    frames_out: List[Dict[str, Any]] = []
    for tok in keep_tokens:
        fm = fm_map.get(tok)
        sc = sc_map.get(tok)
        sg = sig_map.get(tok)
        if fm is None or sc is None:
            continue
        gt_d = gt_by_tok.get(tok, {})
        sig_d: Dict[str, Dict[str, Any]] = {}
        if float(sc.s_r1) >= 0.30:
            ev1 = (
                f"{int(sg.n_unmatched_clusters)} cụm lạ · {int(sg.n_uncertain_pred)} box bất định · {int(sg.n_rare_pred)} pred lớp ít"
                if sg is not None
                else "tín hiệu R1'"
            )
            sig_d["R1"] = {"s": round(float(sc.s_r1), 3), "ev": ev1}
        if float(sc.s_r2) > 0:
            ev2 = f"{int(sg.n_far_sparse_pred)} box dự đoán > 40 m (1–5 điểm)" if sg is not None else "tín hiệu R2'"
            sig_d["R2"] = {"s": round(float(sc.s_r2), 3), "ev": ev2}
        if float(sc.s_r3) > 0:
            ev3 = f"{int(sg.n_pred)} box dự đoán tự tin" if sg is not None else "tín hiệu R3'"
            sig_d["R3"] = {"s": round(float(sc.s_r3), 3), "ev": ev3}
        if float(sc.s_r4) > 0:
            ev4 = (
                f"nhiễu gần {float(sg.near_noise_ratio)*100:.1f}% · giờ {int(fm.local_hour)}h"
                if sg is not None
                else f"giờ {int(fm.local_hour)}h"
            )
            sig_d["R4"] = {"s": round(float(sc.s_r4), 3), "ev": ev4}

        frames_out.append(
            {
                "token": tok,
                "scene": str(fm.scene_name),
                "loc": str(fm.location),
                "localHour": int(fm.local_hour),
                "nearNoise": round(float(sg.near_noise_ratio), 4) if sg is not None else 0.0,
                "nGtObjects": int(gt_cnt_by_tok.get(tok, 0)),
                "rank": int(sc.rank),
                "score": round(float(sc.rarity_score), 4),
                "gt": gt_d,
                "isRareGT": len(gt_d) > 0,
                "isCoda": tok in coda_set,
                "sig": sig_d,
                "preds": pred_by_tok.get(tok, []),
            }
        )

    payload = {
        "mode": "real_colab",
        "n_pool_total": int(len(pool_tokens)),
        "n_exported": int(len(frames_out)),
        "layer_a_summary": layer_a_summary or {},
        "mining_metrics": mining_metrics.to_dict(orient="records") if mining_metrics is not None and len(mining_metrics) else [],
        "frames": frames_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return {"out_path": str(out_path), "n_exported": len(frames_out), "size_kb": round(out_path.stat().st_size / 1024.0, 1)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Điểm vào CLI xuất `frames.json` thật từ các thư mục kết quả trên Google Drive.

    Args:
        argv: Danh sách tham số dòng lệnh tuỳ chọn (mặc định đọc từ `sys.argv`).
    """
    p = argparse.ArgumentParser(description="G5: Xuất frames.json thật từ kết quả Colab cho web/demo.html")
    p.add_argument("--tables_dir", required=True, help="Thư mục bảng G1 (tables/<version>)")
    p.add_argument("--run_dir", required=True, help="Thư mục suy luận G2 (runs/<run_id>)")
    p.add_argument("--mining_dir", required=True, help="Thư mục kết quả G3 (mining/<version>_seed<seed>)")
    p.add_argument("--out_json", required=True, help="Đường dẫn tệp frames.json đầu ra")
    p.add_argument("--max_top", type=int, default=200)
    p.add_argument("--max_base", type=int, default=100)
    args = p.parse_args(argv)

    tdir, rdir, mdir = Path(args.tables_dir), Path(args.run_dir), Path(args.mining_dir)
    summary_path = mdir / "layer_a_summary.json"
    summary_a = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    mm_path = mdir / "mining_metrics.parquet"
    mm_df = pd.read_parquet(mm_path) if mm_path.exists() else None

    res = export_web_frames_json(
        frame_meta=pd.read_parquet(tdir / "frame_meta.parquet"),
        gt_tag=pd.read_parquet(tdir / "gt_tag.parquet"),
        coda_match=pd.read_parquet(tdir / "coda_match.parquet"),
        frame_signal=pd.read_parquet(mdir / "frame_signal.parquet"),
        miner_score=pd.read_parquet(mdir / "miner_score_label_free.parquet"),
        predictions=pd.read_parquet(rdir / "predictions.parquet"),
        object_gt=pd.read_parquet(tdir / "object_gt.parquet"),
        out_path=Path(args.out_json),
        mining_metrics=mm_df,
        layer_a_summary=summary_a,
        max_top_frames=args.max_top,
        max_baseline_frames=args.max_base,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
