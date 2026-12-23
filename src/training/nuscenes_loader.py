"""Bộ nạp dữ liệu LiDAR 1-sweep cho nuScenes và tiện ích chuyển đổi dự đoán sang hệ global."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.training.pointpillars import DETECTION_CLASSES

CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(DETECTION_CLASSES)}

# Mapping from nuScenes fine-grained category names to the 10 official detection classes
# (mirrors nuscenes.eval.detection.utils.category_to_detection_name without extra imports)
NUSCENES_DETECTION_MAP: Dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.construction": "construction_vehicle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "movable_object.barrier": "barrier",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
}


def load_lidar_bin(path: Path) -> np.ndarray:
    """Đọc tệp `.pcd.bin` của nuScenes (5 cột float32) và chuẩn hoá cường độ phản xạ về `[0, 1]`.

    Args:
        path: Đường dẫn tới tệp `LIDAR_TOP/*.pcd.bin`.

    Returns:
        Mảng NumPy `float32` kích thước `(N, 4)` gồm `(x, y, z, intensity_norm)`.
    """
    pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 5)
    out = pts[:, :4].copy()
    out[:, 3] = out[:, 3] / 255.0  # normalize intensity to [0, 1]
    return out


def count_points_in_boxes_bev(points_xy: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Đếm nhanh số điểm LiDAR rơi vào trong hình chiếu BEV xoay của từng hộp 3D.

    Args:
        points_xy: Mảng toạ độ `(N, 2)` của đám mây điểm trên mặt phẳng BEV.
        boxes: Mảng hộp 3D `(M, 7)` dạng `[x, y, z, w, l, h, yaw]` trong hệ LiDAR.

    Returns:
        Mảng số nguyên `(M,)` là số điểm LiDAR nằm trong từng hộp.
    """
    if boxes.shape[0] == 0 or points_xy.shape[0] == 0:
        return np.zeros((boxes.shape[0],), dtype=np.int32)
    counts = np.zeros((boxes.shape[0],), dtype=np.int32)
    px = points_xy[:, 0]
    py = points_xy[:, 1]
    for i, b in enumerate(boxes):
        hw = float(b[3]) * 0.5
        hl = float(b[4]) * 0.5
        rad = math.hypot(hw, hl)
        bx, by = float(b[0]), float(b[1])
        # Lọc nhanh theo hình vuông bao ngoài trước khi xoay toạ độ để tăng tốc CPU 5-10x
        cand = (px >= bx - rad) & (px <= bx + rad) & (py >= by - rad) & (py <= by + rad)
        if not np.any(cand):
            continue
        dx = px[cand] - bx
        dy = py[cand] - by
        c, s = math.cos(-float(b[6])), math.sin(-float(b[6]))
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        counts[i] = int(np.sum((np.abs(lx) <= hl) & (np.abs(ly) <= hw)))
    return counts


class NuScenesLidarDataset(Dataset):
    """Dataset PyTorch đọc LiDAR keyframe (1 sweep) của nuScenes theo danh sách `sample_tokens` chỉ định."""

    def __init__(
        self,
        nusc,
        dataroot: str | Path,
        sample_tokens: Optional[Sequence[str]] = None,
        augment: bool = False,
    ) -> None:
        """Khởi tạo dataset cho một tập con frame cụ thể (vd nhánh A, A+, B, C hoặc val).

        Args:
            nusc: Đối tượng `NuScenes` đã nạp.
            dataroot: Thư mục gốc chứa dữ liệu nuScenes.
            sample_tokens: Danh sách `sample_token` cần đọc (nếu `None` sẽ đọc toàn bộ).
            augment: Bật/tắt tăng cường dữ liệu LiDAR (lật X/Y, xoay, co giãn).
        """
        self.nusc = nusc
        self.dataroot = Path(dataroot)
        self.augment = augment
        self.tokens: List[str] = (
            list(sample_tokens) if sample_tokens is not None else [s["token"] for s in nusc.sample]
        )

    def __len__(self) -> int:
        """Trả về tổng số keyframe trong tập con."""
        return len(self.tokens)

    def _get_lidar_boxes(self, sample_token: str) -> Tuple[Path, np.ndarray, np.ndarray]:
        from pyquaternion import Quaternion

        sample = self.nusc.get("sample", sample_token)
        sd_token = sample["data"]["LIDAR_TOP"]
        sd = self.nusc.get("sample_data", sd_token)
        cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        ep = self.nusc.get("ego_pose", sd["ego_pose_token"])

        lidar_path = self.dataroot / sd["filename"]

        # Precompute global -> ego -> lidar transforms
        ep_t = np.array(ep["translation"], dtype=np.float64)
        ep_q_inv = Quaternion(ep["rotation"]).inverse
        cs_t = np.array(cs["translation"], dtype=np.float64)
        cs_q_inv = Quaternion(cs["rotation"]).inverse

        boxes: List[List[float]] = []
        labels: List[int] = []
        for ann_tok in sample["anns"]:
            ann = self.nusc.get("sample_annotation", ann_tok)
            det_cls = NUSCENES_DETECTION_MAP.get(ann["category_name"])
            if det_cls is None:
                continue
            # Global -> ego -> lidar
            center = np.array(ann["translation"], dtype=np.float64)
            center = ep_q_inv.rotate(center - ep_t)
            center = cs_q_inv.rotate(center - cs_t)

            q = cs_q_inv * ep_q_inv * Quaternion(ann["rotation"])
            yaw = float(q.yaw_pitch_roll[0])
            w, l, h = ann["size"]  # nuScenes order: width, length, height
            boxes.append([float(center[0]), float(center[1]), float(center[2]), float(w), float(l), float(h), yaw])
            labels.append(CLASS_TO_IDX[det_cls])

        boxes_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 7), dtype=np.float32)
        labels_arr = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)
        return lidar_path, boxes_arr, labels_arr

    @staticmethod
    def _augment(pts: np.ndarray, boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Random flip along X (mirror Y)
        if np.random.rand() < 0.5:
            pts[:, 1] = -pts[:, 1]
            if boxes.shape[0] > 0:
                boxes[:, 1] = -boxes[:, 1]
                boxes[:, 6] = -boxes[:, 6]
        # Random flip along Y (mirror X)
        if np.random.rand() < 0.5:
            pts[:, 0] = -pts[:, 0]
            if boxes.shape[0] > 0:
                boxes[:, 0] = -boxes[:, 0]
                boxes[:, 6] = math.pi - boxes[:, 6]
        # Random global rotation in [-pi/4, pi/4]
        ang = float(np.random.uniform(-math.pi / 4.0, math.pi / 4.0))
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts[:, :2] = pts[:, :2] @ rot.T
        if boxes.shape[0] > 0:
            boxes[:, :2] = boxes[:, :2] @ rot.T
            boxes[:, 6] = boxes[:, 6] + ang
        # Random global scale [0.95, 1.05]
        sc = float(np.random.uniform(0.95, 1.05))
        pts[:, :3] *= sc
        if boxes.shape[0] > 0:
            boxes[:, :6] *= sc
        return pts, boxes

    def __getitem__(self, idx: int) -> Dict[str, object]:
        """Đọc đám mây điểm LiDAR và hộp nhãn 3D hệ LiDAR của keyframe thứ `idx`.

        Args:
            idx: Chỉ số phần tử trong `self.tokens`.

        Returns:
            Từ điển chứa `token`, `points`, `gt_boxes` và `gt_labels`.
        """
        token = self.tokens[idx]
        lidar_path, boxes, labels = self._get_lidar_boxes(token)
        pts = load_lidar_bin(lidar_path)
        if self.augment:
            pts, boxes = self._augment(pts, boxes)
        return {
            "token": token,
            "points": torch.from_numpy(pts),
            "gt_boxes": torch.from_numpy(boxes),
            "gt_labels": torch.from_numpy(labels),
        }


def collate_lidar_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Gom các mẫu đám mây điểm có số điểm khác nhau thành một lô dạng danh sách tensor.

    Args:
        batch: Danh sách từ điển mẫu trả về bởi `NuScenesLidarDataset.__getitem__`.

    Returns:
        Từ điển lô gồm danh sách `tokens`, `points`, `gt_boxes`, `gt_labels`.
    """
    return {
        "tokens": [b["token"] for b in batch],
        "points": [b["points"] for b in batch],
        "gt_boxes": [b["gt_boxes"] for b in batch],
        "gt_labels": [b["gt_labels"] for b in batch],
    }


def lidar_preds_to_nuscenes_global(
    nusc,
    sample_token: str,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
) -> List[Dict[str, object]]:
    """Chuyển hộp dự đoán từ hệ toạ độ LiDAR về hệ toạ độ global theo đúng định dạng nộp nuScenes.

    Args:
        nusc: Đối tượng `NuScenes` chứa thông tin hiệu chuẩn và `ego_pose`.
        sample_token: Mã định danh keyframe.
        boxes: Mảng hộp dự đoán `(K, 7)` trong hệ LiDAR.
        scores: Mảng độ tin cậy `(K,)`.
        labels: Mảng chỉ số lớp `(K,)`.

    Returns:
        Danh sách bản ghi JSON chuẩn đầu vào cho `DetectionEval`.
    """
    from pyquaternion import Quaternion

    sample = nusc.get("sample", sample_token)
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])

    cs_t = np.array(cs["translation"], dtype=np.float64)
    cs_q = Quaternion(cs["rotation"])
    ep_t = np.array(ep["translation"], dtype=np.float64)
    ep_q = Quaternion(ep["rotation"])

    results = []
    for box, score, cls_idx in zip(boxes, scores, labels):
        # Lidar -> ego -> global
        center = cs_q.rotate(box[:3].astype(np.float64)) + cs_t
        center = ep_q.rotate(center) + ep_t
        q_local = Quaternion(axis=[0, 0, 1], angle=float(box[6]))
        q_global = ep_q * cs_q * q_local
        cls_name = DETECTION_CLASSES[int(cls_idx)]
        results.append(
            {
                "sample_token": sample_token,
                "translation": center.tolist(),
                "size": [float(box[3]), float(box[4]), float(box[5])],
                "rotation": q_global.elements.tolist(),
                "velocity": [0.0, 0.0],
                "detection_name": cls_name,
                "detection_score": float(score),
                "attribute_name": "",
            }
        )
    return results
