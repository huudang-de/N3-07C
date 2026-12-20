"""Kiểm thử mô hình thuần PyTorch `PointPillarsCenterNet` và quy trình lưu/resume checkpoint."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.training.nuscenes_loader import collate_lidar_batch, count_points_in_boxes_bev
from src.training.pointpillars import PointPillarsCenterNet
from src.training.train_pp import train_model


class _DummyLidarDataset(Dataset):
    """Dataset giả lập đám mây điểm LiDAR dùng cho kiểm thử nhanh trên CPU."""

    def __init__(self, n: int = 4) -> None:
        """Khởi tạo dataset giả lập gồm `n` frame."""
        self.n = n

    def __len__(self) -> int:
        """Trả về số lượng frame giả lập."""
        return self.n

    def __getitem__(self, idx: int):
        """Sinh cặp đám mây điểm và 2 hộp nhãn mẫu tại chỉ số `idx`."""
        g = torch.Generator().manual_seed(100 + idx)
        pts = torch.rand((200, 4), generator=g)
        pts[:, 0] = pts[:, 0] * 80.0 - 40.0
        pts[:, 1] = pts[:, 1] * 80.0 - 40.0
        pts[:, 2] = pts[:, 2] * 4.0 - 2.0
        boxes = torch.tensor(
            [[10.0, -5.0, 0.0, 1.9, 4.5, 1.6, 0.2], [-25.0, 15.0, -0.3, 0.7, 0.7, 1.7, 1.1]],
            dtype=torch.float32,
        )
        labels = torch.tensor([0, 8], dtype=torch.long)
        return {"token": f"tok_{idx}", "points": pts, "gt_boxes": boxes, "gt_labels": labels}


def test_forward_loss_decode():
    """Xác nhận lan truyền xuôi, tính loss/lan truyền ngược và giải mã hộp 3D sau circle NMS không lỗi."""
    model = PointPillarsCenterNet()
    ds = _DummyLidarDataset(2)
    batch = collate_lidar_batch([ds[0], ds[1]])
    preds = model(batch["points"])
    assert preds["hm"].shape == (2, 10, 128, 128)
    loss, stats = model.compute_loss(preds, batch["gt_boxes"], batch["gt_labels"])
    assert torch.isfinite(loss)
    loss.backward()
    dec = model.decode(preds, score_thr=0.05, max_per_frame=20)
    assert len(dec) == 2
    assert dec[0]["boxes"].shape[1] == 7


def test_empty_pointcloud_handled():
    """Xác nhận mô hình xử lý an toàn trường hợp frame có đám mây điểm rỗng `(0, 4)`."""
    model = PointPillarsCenterNet()
    preds = model([torch.zeros((0, 4))])
    assert preds["hm"].shape == (1, 10, 128, 128)


def test_count_points_in_boxes_bev():
    """Xác nhận hàm `count_points_in_boxes_bev` đếm chính xác số điểm LiDAR rơi vào trong hộp xoay BEV."""
    pts = np.array([[10.0, 5.0], [10.5, 5.2], [50.0, 50.0]], dtype=np.float32)
    boxes = np.array([[10.0, 5.0, 0.0, 2.0, 4.0, 1.5, 0.0]], dtype=np.float32)
    cnt = count_points_in_boxes_bev(pts, boxes)
    assert int(cnt[0]) == 2


def test_train_save_and_resume():
    """Xác nhận `train_model` lưu checkpoint epoch 1 và resume mượt sang epoch 2 không lỗi scheduler."""
    ds = _DummyLidarDataset(4)
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "smoke"
        r1 = train_model(ds, collate_lidar_batch, run_dir, epochs=1, batch_size=2, num_workers=0, seed=42)
        ckpt1 = Path(r1["last_ckpt"])
        assert ckpt1.exists()
        r2 = train_model(
            ds, collate_lidar_batch, run_dir, epochs=2, batch_size=2, num_workers=0, seed=42, resume_ckpt=ckpt1
        )
        assert Path(r2["last_ckpt"]).exists()
        assert len(r2["history"]) == 1 and r2["history"][0]["epoch"] == 2


if __name__ == "__main__":
    test_forward_loss_decode()
    test_empty_pointcloud_handled()
    test_count_points_in_boxes_bev()
    test_train_save_and_resume()
    print("ALL POINTPILLARS TESTS PASSED!")
