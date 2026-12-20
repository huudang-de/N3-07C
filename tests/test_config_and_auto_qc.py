"""Kiểm thử cấu hình `src/config.yaml`, tái lập `TRAIN_SUBSET`, augmentation và Auto QC 3D.

Bám sát các tiêu chí trong `tests/README.md` (Day 09, Day 14, Day 26, Day 27):
- Kiểm tra tính hợp lệ của `src/config.yaml`.
- Kiểm tra tính tái lập theo seed cho `build_g4_train_subsets`.
- Kiểm tra hàm tăng cường dữ liệu LiDAR (`NuScenesLidarDataset._augment`).
- Kiểm tra Auto QC 3D: bất thường cao độ đáy cuboid (`z`), biến động kích thước qua chuỗi frame
  và độ khớp `IoU >= 0.70` khi chiếu kiểm chéo 3D→2D.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import yaml

from src.eval.eval_layer_a import build_g4_train_subsets
from src.training.nuscenes_loader import NuScenesLidarDataset

ROOT = Path(__file__).resolve().parents[1]


def check_ground_z_anomalies(
    boxes_zh: Sequence[Tuple[float, float]],
    expected_ground_z: float = -1.73,
    tol_m: float = 0.50,
) -> List[int]:
    """Phát hiện chỉ số các hộp 3D có đáy `z - h/2` lệch khỏi mặt đất quá ngưỡng `tol_m` (Day 25).

    Args:
        boxes_zh: Danh sách cặp `(z_center, height)` của từng cuboid (mét).
        expected_ground_z: Cao độ mặt đất chuẩn trong hệ LiDAR (mét).
        tol_m: Độ lệch tối đa cho phép (mét).

    Returns:
        Danh sách chỉ số các cuboid bất thường về cao độ.
    """
    bad = []
    for idx, (z_c, h) in enumerate(boxes_zh):
        z_bottom = float(z_c) - 0.5 * float(h)
        if abs(z_bottom - expected_ground_z) > tol_m:
            bad.append(idx)
    return bad


def check_temporal_size_drift(lengths: Sequence[float], max_rel_jump: float = 0.25) -> List[int]:
    """Phát hiện frame bị co/giãn kích thước bất hợp lý trong cùng một track 3D (Day 14 / Day 26).

    Args:
        lengths: Chuỗi chiều dài `L` của cùng một đối tượng qua các frame liên tiếp (mét).
        max_rel_jump: Mức biến động tương đối tối đa cho phép giữa 2 frame liên tiếp.

    Returns:
        Danh sách vị trí `t` có mức nhảy vượt ngưỡng `max_rel_jump`.
    """
    drifts = []
    for t in range(1, len(lengths)):
        prev_l = max(1e-6, float(lengths[t - 1]))
        if abs(float(lengths[t]) - prev_l) / prev_l > max_rel_jump:
            drifts.append(t)
    return drifts


def compute_iou_2d(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Tính chỉ số IoU giữa 2 hộp 2D `(x1, y1, x2, y2)` dùng kiểm chéo chiếu 3D→2D (Day 27).

    Args:
        box_a: Hộp 2D thứ nhất `(x1, y1, x2, y2)`.
        box_b: Hộp 2D thứ hai `(x1, y1, x2, y2)`.

    Returns:
        Giá trị IoU trong đoạn `[0.0, 1.0]`.
    """
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def test_config_yaml_validity():
    """Xác nhận `src/config.yaml` đủ khoá bắt buộc và đúng ràng buộc thiết kế v2."""
    cfg = yaml.safe_load((ROOT / "src/config.yaml").read_text(encoding="utf-8"))
    for section in ("project", "paths", "split", "ground_truth", "miner", "evaluation_layer_a", "training_layer_b"):
        assert section in cfg, f"Thiếu mục {section} trong config.yaml"

    assert cfg["split"]["by_scene"] is True, "Bắt buộc chia theo scene để chống rò dữ liệu"
    assert cfg["ground_truth"]["r2_min_lidar_pts"] >= 1, "R2 phải loại box 0 điểm bị che khuất"
    assert cfg["miner"]["pred_score_save_min"] <= 0.15, "Ngưỡng lưu PREDICTION phải thấp để giữ box bất định"
    assert cfg["miner"]["min_time_gap_sec"] >= 3.0, "Giãn thời gian đa dạng tối thiểu 3 giây (Day 19)"

    seeds = cfg["training_layer_b"]["seeds"]
    assert len(seeds) == 3 and len(set(seeds)) == 3, "Lớp B phải chạy 3 seed khác nhau"
    c10 = set(cfg["training_layer_b"]["eval_classes_10"])
    c5 = set(cfg["training_layer_b"]["eval_rare_subset_5"])
    assert len(c10) == 10 and c5.issubset(c10), "5 lớp ít phải là tập con của 10 lớp đánh giá chuẩn"


def test_train_subset_reproducibility():
    """Xác nhận chạy lại `build_g4_train_subsets` với cùng seed cho kết quả giống hệt nhau."""
    n0 = [f"n0_{i}" for i in range(10)]
    pool = [f"p_{i}" for i in range(30)]
    s1 = build_g4_train_subsets(n0, pool, pool, list(reversed(pool)), m_select=10, baseline_seed=99)
    s2 = build_g4_train_subsets(n0, pool, pool, list(reversed(pool)), m_select=10, baseline_seed=99)
    assert s1 == s2, "Cùng seed phải sinh cùng tập TRAIN_SUBSET"
    assert set(s1["A_plus"]) != set(s1["B"]) or s1["A_plus"] != s1["B"]


def test_lidar_augmentation_preserves_shape_and_finite():
    """Xác nhận tăng cường dữ liệu LiDAR giữ đúng kích thước mảng và không sinh NaN/Inf."""
    np.random.seed(42)
    pts = np.random.randn(50, 4).astype(np.float32) * 10.0
    boxes = np.array([[10.0, -5.0, 0.0, 1.9, 4.5, 1.6, 0.3]], dtype=np.float32)
    pts_aug, boxes_aug = NuScenesLidarDataset._augment(pts.copy(), boxes.copy())
    assert pts_aug.shape == pts.shape and boxes_aug.shape == boxes.shape
    assert np.all(np.isfinite(pts_aug)) and np.all(np.isfinite(boxes_aug))


def test_auto_qc_3d_rules():
    """Kiểm thử 3 quy tắc Auto QC 3D từ Day 14, Day 25, Day 26 và Day 27."""
    # 1) Cao độ mặt đất z (đáy chuẩn ~ -1.73m; box 1 lơ lửng +0.5m phải bị gắn cờ)
    bad_z = check_ground_z_anomalies([(-0.98, 1.5), (1.25, 1.5)], expected_ground_z=-1.73, tol_m=0.50)
    assert bad_z == [1]

    # 2) Co kích thước bất thường trong chuỗi track (4.5m tụt xuống 2.8m ở frame 2)
    drifts = check_temporal_size_drift([4.50, 4.45, 2.80, 2.85], max_rel_jump=0.25)
    assert drifts == [2]

    # 3) Khớp 2D-3D IoU (đúng ví dụ Day 27: hộp 200x120 lệch 20px -> 0.82 >= 0.7; lệch 50px -> 0.60 < 0.7)
    gt_2d = (0.0, 0.0, 200.0, 120.0)
    iou_ok = compute_iou_2d(gt_2d, (20.0, 0.0, 220.0, 120.0))
    iou_bad = compute_iou_2d(gt_2d, (50.0, 0.0, 250.0, 120.0))
    assert abs(iou_ok - (21600.0 / 26400.0)) < 1e-4 and iou_ok >= 0.70
    assert abs(iou_bad - (18000.0 / 30000.0)) < 1e-4 and iou_bad < 0.70


if __name__ == "__main__":
    test_config_yaml_validity()
    test_train_subset_reproducibility()
    test_lidar_augmentation_preserves_shape_and_finite()
    test_auto_qc_3d_rules()
    print("ALL CONFIG & AUTO-QC 3D TESTS PASSED!")
