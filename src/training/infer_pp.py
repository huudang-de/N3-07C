"""G2 — Suy luận không nhìn nhãn: chạy `PointPillarsCenterNet` và xuất `PREDICTION` + `pc_stats`.

Tuyệt đối chỉ đọc `frame_meta.parquet` và tệp đám mây điểm `.pcd.bin`. Lưu các hộp sau
circle NMS với `score >= 0.10` để giữ lại các hộp bất định (`0.20–0.50`) cho tín hiệu R1′.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.training.nuscenes_loader import count_points_in_boxes_bev, load_lidar_bin
from src.training.pointpillars import DETECTION_CLASSES, PointPillarsCenterNet


def compute_pc_frame_stats(
    pts: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    near_radius_m: float = 3.0,
    crowd_score_min: float = 0.30,
) -> Dict[str, Any]:
    """Tính thống kê đám mây điểm không nhìn nhãn: tỉ lệ nhiễu gần (mưa) và số cụm điểm lạ.

    Args:
        pts: Đám mây điểm LiDAR `(N, 4)` của một keyframe.
        pred_boxes: Các hộp 3D dự đoán `(K, 7)` trong hệ LiDAR.
        pred_scores: Độ tin cậy tương ứng `(K,)`.
        near_radius_m: Bán kính quanh cảm biến (mét) để đo tỉ lệ nhiễu phản xạ do mưa.
        crowd_score_min: Ngưỡng tự tin xác định các hộp đã che phủ vật thể quen thuộc.

    Returns:
        Từ điển gồm `n_total_pts`, `near_noise_ratio` và `n_unmatched_clusters`.
    """
    n_total = int(pts.shape[0])
    if n_total == 0:
        return {"n_total_pts": 0, "near_noise_ratio": 0.0, "n_unmatched_clusters": 0}

    xy = pts[:, :2]
    z = pts[:, 2]
    dists = np.hypot(xy[:, 0], xy[:, 1])

    # Rain backscatter signal: elevated/scattered points close to sensor (0.5m < r <= near_radius_m, z > -1.2m)
    near_mask = (dists > 0.5) & (dists <= near_radius_m) & (z > -1.2)
    near_noise_ratio = float(np.sum(near_mask) / max(1, n_total))

    # Unmatched object-like clusters: above-ground points (-0.8m < z < 2.2m, 2m < r < 45m) outside confident boxes
    fg_mask = (z > -0.8) & (z < 2.2) & (dists > 2.0) & (dists < 45.0)
    fg_xy = xy[fg_mask]
    if fg_xy.shape[0] < 8:
        return {"n_total_pts": n_total, "near_noise_ratio": near_noise_ratio, "n_unmatched_clusters": 0}

    conf_boxes = pred_boxes[pred_scores >= crowd_score_min] if pred_boxes.shape[0] > 0 else pred_boxes
    if conf_boxes.shape[0] > 0:
        covered = np.zeros(fg_xy.shape[0], dtype=bool)
        fx, fy = fg_xy[:, 0], fg_xy[:, 1]
        for b in conf_boxes:
            hw = float(b[3]) * 0.5 + 0.35
            hl = float(b[4]) * 0.5 + 0.35
            rad = math.hypot(hw, hl)
            bx, by = float(b[0]), float(b[1])
            cand = (~covered) & (fx >= bx - rad) & (fx <= bx + rad) & (fy >= by - rad) & (fy <= by + rad)
            if not np.any(cand):
                continue
            dx = fx[cand] - bx
            dy = fy[cand] - by
            c, s = math.cos(-float(b[6])), math.sin(-float(b[6]))
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            in_box = (np.abs(lx) <= hl) & (np.abs(ly) <= hw)
            if np.any(in_box):
                idx_cand = np.flatnonzero(cand)
                covered[idx_cand[in_box]] = True
        unmatched_xy = fg_xy[~covered]
    else:
        unmatched_xy = fg_xy

    if unmatched_xy.shape[0] < 8:
        return {"n_total_pts": n_total, "near_noise_ratio": near_noise_ratio, "n_unmatched_clusters": 0}

    # Fast 1.0m BEV grid occupancy count: count dense isolated cells (>= 8 pts) as unmatched clusters
    gx = np.floor(unmatched_xy[:, 0]).astype(np.int32)
    gy = np.floor(unmatched_xy[:, 1]).astype(np.int32)
    keys = gx.astype(np.int64) * 100000 + gy.astype(np.int64)
    _, counts = np.unique(keys, return_counts=True)
    n_unmatched = int(np.sum(counts >= 8))

    return {
        "n_total_pts": n_total,
        "near_noise_ratio": near_noise_ratio,
        "n_unmatched_clusters": n_unmatched,
    }


class _LidarMetaOnlyDataset(Dataset):
    """Dataset suy luận chỉ đọc đường dẫn `.pcd.bin` từ `FRAME_META`."""

    def __init__(self, frame_meta: pd.DataFrame, dataroot: Path) -> None:
        """Khởi tạo dataset suy luận từ bảng `FRAME_META`.

        Args:
            frame_meta: Bảng chứa `sample_token` và `lidar_path`.
            dataroot: Thư mục gốc chứa dữ liệu nuScenes.
        """
        self.tokens = frame_meta["sample_token"].tolist()
        self.paths = [dataroot / p for p in frame_meta["lidar_path"].tolist()]

    def __len__(self) -> int:
        """Trả về số lượng frame cần suy luận."""
        return len(self.tokens)

    def __getitem__(self, idx: int) -> Tuple[str, np.ndarray]:
        """Đọc cặp `(sample_token, points_np)` tại chỉ số `idx`."""
        return self.tokens[idx], load_lidar_bin(self.paths[idx])


def _collate_infer(batch: List[Tuple[str, np.ndarray]]) -> Tuple[List[str], List[np.ndarray]]:
    return [b[0] for b in batch], [b[1] for b in batch]


@torch.no_grad()
def run_inference(
    ckpt_path: Path,
    frame_meta: pd.DataFrame,
    dataroot: Path,
    model_run_id: str,
    out_dir: Path,
    score_thr: float = 0.10,
    batch_size: int = 8,
    num_workers: int = 2,
    near_radius_m: float = 3.0,
    crowd_score_min: float = 0.30,
) -> Dict[str, Any]:
    """Chạy suy luận mô hình base A trên `frame_meta`, lưu `predictions.parquet` và `pc_stats.parquet`.

    Args:
        ckpt_path: Đường dẫn checkpoint `.pth` của mô hình base A.
        frame_meta: Bảng `FRAME_META` của tập cần suy luận (vd `calib + pool`).
        dataroot: Thư mục gốc chứa tệp LiDAR `.pcd.bin`.
        model_run_id: Mã định danh lượt chạy mô hình.
        out_dir: Thư mục lưu `predictions.parquet`, `pc_stats.parquet` và `infer_meta.json`.
        score_thr: Ngưỡng lưu dự đoán sau NMS (mặc định `0.10`).
        batch_size: Kích thước lô suy luận.
        num_workers: Số luồng đọc dữ liệu.
        near_radius_m: Bán kính đo nhiễu gần cho tín hiệu mưa.
        crowd_score_min: Ngưỡng độ tin cậy khi tách cụm điểm lạ.

    Returns:
        Từ điển metadata lượt suy luận gồm số frame, số box dự đoán và thời gian chạy (giây).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = PointPillarsCenterNet().to(device).eval()
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    ds = _LidarMetaOnlyDataset(frame_meta, dataroot)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate_infer)

    pred_rows: List[Dict[str, Any]] = []
    pc_rows: List[Dict[str, Any]] = []
    pred_id = 0

    t0 = time.time()
    try:
        from tqdm.auto import tqdm
        it = tqdm(loader, total=len(loader), desc=f"Infer {model_run_id}")
    except Exception:
        it = loader
    for tokens, pts_np_list in it:
        pts_t_list = [torch.from_numpy(p) for p in pts_np_list]
        with torch.amp.autocast("cuda", enabled=use_amp):
            raw = model(pts_t_list)
        decoded = model.decode(raw, score_thr=score_thr, max_per_frame=200)

        for tok, pts_np, dec in zip(tokens, pts_np_list, decoded):
            boxes = dec["boxes"].cpu().numpy()
            scores = dec["scores"].cpu().numpy()
            labels = dec["labels"].cpu().numpy()

            pts_counts = count_points_in_boxes_bev(pts_np[:, :2], boxes)
            for b, sc, lbl, n_pts in zip(boxes, scores, labels, pts_counts):
                pred_rows.append(
                    {
                        "pred_id": f"{model_run_id}_{pred_id}",
                        "model_run_id": model_run_id,
                        "sample_token": tok,
                        "class_name": DETECTION_CLASSES[int(lbl)],
                        "score": float(sc),
                        "x": float(b[0]),
                        "y": float(b[1]),
                        "z": float(b[2]),
                        "w": float(b[3]),
                        "l": float(b[4]),
                        "h": float(b[5]),
                        "yaw": float(b[6]),
                        "distance_m": float(math.hypot(float(b[0]), float(b[1]))),
                        "pts_in_box": int(n_pts),
                    }
                )
                pred_id += 1

            st = compute_pc_frame_stats(
                pts_np, boxes, scores, near_radius_m=near_radius_m, crowd_score_min=crowd_score_min
            )
            st["model_run_id"] = model_run_id
            st["sample_token"] = tok
            pc_rows.append(st)

    elapsed = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_cols = [
        "pred_id", "model_run_id", "sample_token", "class_name", "score",
        "x", "y", "z", "w", "l", "h", "yaw", "distance_m", "pts_in_box",
    ]
    pred_df = pd.DataFrame(pred_rows, columns=pred_cols)
    pc_df = pd.DataFrame(
        pc_rows, columns=["model_run_id", "sample_token", "n_total_pts", "near_noise_ratio", "n_unmatched_clusters"]
    )

    pred_df.to_parquet(out_dir / "predictions.parquet", index=False)
    pc_df.to_parquet(out_dir / "pc_stats.parquet", index=False)

    meta = {
        "model_run_id": model_run_id,
        "ckpt_path": str(ckpt_path),
        "n_frames": int(len(frame_meta)),
        "n_predictions": int(len(pred_df)),
        "score_thr": score_thr,
        "inference_seconds": round(elapsed, 2),
    }
    (out_dir / "infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Điểm vào CLI chạy suy luận không nhìn nhãn từ dòng lệnh.

    Args:
        argv: Danh sách tham số dòng lệnh tuỳ chọn (mặc định đọc từ `sys.argv`).
    """
    p = argparse.ArgumentParser(description="G2: Run label-free inference on nuScenes keyframes")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--frame_meta", required=True)
    p.add_argument("--tokens_file", default=None)
    p.add_argument("--dataroot", required=True)
    p.add_argument("--model_run_id", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--score_thr", type=float, default=0.10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(argv)

    fm = pd.read_parquet(args.frame_meta)
    if args.tokens_file:
        toks = set(json.loads(Path(args.tokens_file).read_text(encoding="utf-8")))
        fm = fm[fm["sample_token"].isin(toks)].reset_index(drop=True)

    meta = run_inference(
        ckpt_path=Path(args.ckpt),
        frame_meta=fm,
        dataroot=Path(args.dataroot),
        model_run_id=args.model_run_id,
        out_dir=Path(args.out_dir),
        score_thr=args.score_thr,
        batch_size=args.batch_size,
        num_workers=args.workers,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
