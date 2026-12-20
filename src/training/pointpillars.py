"""Mô hình PointPillars + CenterHead thuần PyTorch cho dữ liệu LiDAR 1-sweep nuScenes.

Không phụ thuộc `spconv`, `OpenPCDet` hay phần mở rộng C++/CUDA ngoài — chạy ổn định
trên mọi phiên bản PyTorch/CUDA/Python (bao gồm Google Colab Python 3.13 + CUDA 13.0).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DETECTION_CLASSES: Tuple[str, ...] = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)

# Standard nuScenes LiDAR range (covers >40m rare slice up to 51.2m)
PC_RANGE: Tuple[float, ...] = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
VOXEL_SIZE: Tuple[float, float] = (0.2, 0.2)  # 512 x 512 BEV grid
OUT_STRIDE: int = 4  # 128 x 128 CenterHead output (0.8 m / cell)


class PillarEncoder(nn.Module):
    """Bộ mã hoá PointPillars thuần PyTorch dùng `scatter_reduce_` tạo bản đồ BEV 2D."""

    def __init__(
        self,
        pc_range: Tuple[float, ...] = PC_RANGE,
        voxel_size: Tuple[float, float] = VOXEL_SIZE,
        in_channels: int = 4,
        out_channels: int = 64,
    ) -> None:
        """Khởi tạo bộ mã hoá pillar.

        Args:
            pc_range: Giới hạn không gian `(x_min, y_min, z_min, x_max, y_max, z_max)` (mét).
            voxel_size: Kích thước ô pillar `(vx, vy)` trên mặt phẳng BEV (mét).
            in_channels: Số kênh đầu vào của mỗi điểm LiDAR (mặc định 4: `x, y, z, intensity`).
            out_channels: Số kênh đặc trưng xuất ra trên bản đồ BEV.
        """
        super().__init__()
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.out_channels = out_channels
        self.grid_w = int(round((pc_range[3] - pc_range[0]) / voxel_size[0]))
        self.grid_h = int(round((pc_range[4] - pc_range[1]) / voxel_size[1]))

        # Features per point: [x, y, z, intensity, dx_mean, dy_mean, dz_mean, dx_cell, dy_cell]
        self.mlp = nn.Sequential(
            nn.Linear(in_channels + 5, out_channels, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, points_list: List[torch.Tensor]) -> torch.Tensor:
        """Mã hoá danh sách đám mây điểm của lô thành ảnh đặc trưng BEV `(B, C, H, W)`.

        Args:
            points_list: Danh sách `B` tensor đám mây điểm, mỗi tensor có dạng `(N_i, 4)`.

        Returns:
            Tensor bản đồ BEV kích thước `(B, out_channels, grid_h, grid_w)`.
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        B = len(points_list)
        H, W, C = self.grid_h, self.grid_w, self.out_channels
        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range
        vx, vy = self.voxel_size

        feat_chunks = []
        flat_idx_chunks = []
        for b, pts in enumerate(points_list):
            if pts.numel() == 0:
                continue
            pts = pts.to(device=device, dtype=dtype)
            mask = (
                (pts[:, 0] >= x_min) & (pts[:, 0] < x_max)
                & (pts[:, 1] >= y_min) & (pts[:, 1] < y_max)
                & (pts[:, 2] >= z_min) & (pts[:, 2] < z_max)
            )
            pts = pts[mask]
            if pts.shape[0] == 0:
                continue

            gx = torch.floor((pts[:, 0] - x_min) / vx).long().clamp(0, W - 1)
            gy = torch.floor((pts[:, 1] - y_min) / vy).long().clamp(0, H - 1)
            cell_id = gy * W + gx

            # Compute per-pillar point mean via unique inverse indices
            uniq_cells, inv = torch.unique(cell_id, return_inverse=True)
            n_cells = uniq_cells.shape[0]
            counts = torch.zeros(n_cells, device=device, dtype=dtype)
            counts.index_add_(0, inv, torch.ones_like(pts[:, 0]))
            sum_xyz = torch.zeros((n_cells, 3), device=device, dtype=dtype)
            sum_xyz.index_add_(0, inv, pts[:, :3])
            mean_xyz = sum_xyz / counts.unsqueeze(1).clamp(min=1.0)
            d_mean = pts[:, :3] - mean_xyz[inv]

            xc = x_min + (gx.to(dtype) + 0.5) * vx
            yc = y_min + (gy.to(dtype) + 0.5) * vy
            d_cell = torch.stack([pts[:, 0] - xc, pts[:, 1] - yc], dim=1)

            p_feat = torch.cat([pts[:, :4], d_mean, d_cell], dim=1)
            feat_chunks.append(p_feat)
            flat_idx_chunks.append(b * (H * W) + cell_id)

        if not feat_chunks:
            return torch.zeros((B, C, H, W), device=device, dtype=dtype)

        all_feats = torch.cat(feat_chunks, dim=0)
        all_idx = torch.cat(flat_idx_chunks, dim=0)
        encoded = self.mlp(all_feats)

        # Allocate canvas with encoded.dtype so CUDA AMP (float16/bfloat16) matches src
        canvas = torch.zeros((B * H * W, C), device=device, dtype=encoded.dtype)
        idx_exp = all_idx.unsqueeze(1).expand(-1, C)
        canvas.scatter_reduce_(0, idx_exp, encoded, reduce="amax", include_self=False)
        return canvas.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()


def _conv_block(in_c: int, out_c: int, stride: int, n_layers: int) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    ]
    for _ in range(n_layers - 1):
        layers += [
            nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class BEVBackbone(nn.Module):
    """Xương sống CNN 2D 3 tầng chuẩn PointPillars kết hợp FPN tại stride 4 (`128 × 128`)."""

    def __init__(self, in_channels: int = 64, out_channels: int = 256) -> None:
        """Khởi tạo xương sống BEV 2D.

        Args:
            in_channels: Số kênh đầu vào từ `PillarEncoder`.
            out_channels: Số kênh đặc trưng hợp nhất đưa vào đầu phát hiện.
        """
        super().__init__()
        self.block1 = _conv_block(in_channels, 64, stride=2, n_layers=3)   # 256x256
        self.block2 = _conv_block(64, 128, stride=2, n_layers=4)           # 128x128
        self.block3 = _conv_block(128, 256, stride=2, n_layers=4)          # 64x64

        self.up1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(128, 128, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(384, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trích và hợp nhất đặc trưng đa tỉ lệ từ bản đồ BEV.

        Args:
            x: Tensor đầu vào kích thước `(B, in_channels, 512, 512)`.

        Returns:
            Tensor đặc trưng đã hợp nhất kích thước `(B, out_channels, 128, 128)`.
        """
        x1 = self.block1(x)
        x2 = self.block2(x1)
        x3 = self.block3(x2)
        return self.fuse(torch.cat([self.up1(x1), self.up2(x2), self.up3(x3)], dim=1))


class CenterHead(nn.Module):
    """Đầu dự đoán không neo (anchor-free) kiểu CenterPoint cho 10 lớp chuẩn nuScenes."""

    def __init__(self, in_channels: int = 256, num_classes: int = len(DETECTION_CLASSES)) -> None:
        """Khởi tạo các nhánh dự đoán heatmap, độ lệch tâm, cao độ, kích thước và góc quay.

        Args:
            in_channels: Số kênh đặc trưng đầu vào từ `BEVBackbone`.
            num_classes: Số lớp phát hiện (mặc định 10 lớp chuẩn nuScenes).
        """
        super().__init__()
        self.num_classes = num_classes
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.hm = nn.Conv2d(128, num_classes, 1)
        self.reg = nn.Conv2d(128, 2, 1)     # dx, dy in grid cells
        self.height = nn.Conv2d(128, 1, 1)  # z center (m)
        self.dim = nn.Conv2d(128, 3, 1)     # log(w), log(l), log(h)
        self.rot = nn.Conv2d(128, 2, 1)     # sin(yaw), cos(yaw)

        # Focal loss prior init (p=0.1 -> bias ~ -2.19)
        nn.init.constant_(self.hm.bias, -2.19)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Dự đoán các bản đồ đầu ra `hm`, `reg`, `height`, `dim`, `rot`.

        Args:
            x: Tensor đặc trưng BEV kích thước `(B, in_channels, H, W)`.

        Returns:
            Từ điển 5 tensor đầu ra tương ứng với heatmap và các nhánh hồi quy 3D.
        """
        f = self.shared(x)
        return {
            "hm": self.hm(f),
            "reg": self.reg(f),
            "height": self.height(f),
            "dim": self.dim(f),
            "rot": self.rot(f),
        }


class PointPillarsCenterNet(nn.Module):
    """Mô hình phát hiện 3D hoàn chỉnh kết hợp `PillarEncoder`, `BEVBackbone` và `CenterHead`."""

    def __init__(
        self,
        num_classes: int = len(DETECTION_CLASSES),
        pc_range: Tuple[float, ...] = PC_RANGE,
        voxel_size: Tuple[float, float] = VOXEL_SIZE,
    ) -> None:
        """Khởi tạo toàn bộ kiến trúc `PointPillarsCenterNet`.

        Args:
            num_classes: Số lớp phát hiện (mặc định 10 lớp chuẩn nuScenes).
            pc_range: Giới hạn không gian đám mây điểm `(x_min, y_min, z_min, x_max, y_max, z_max)`.
            voxel_size: Kích thước ô pillar `(vx, vy)` trên mặt phẳng BEV.
        """
        super().__init__()
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.out_stride = OUT_STRIDE
        self.num_classes = num_classes

        self.encoder = PillarEncoder(pc_range=pc_range, voxel_size=voxel_size)
        self.backbone = BEVBackbone(in_channels=64, out_channels=256)
        self.head = CenterHead(in_channels=256, num_classes=num_classes)

        self.out_w = self.encoder.grid_w // self.out_stride
        self.out_h = self.encoder.grid_h // self.out_stride

    def forward(self, points_list: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Chạy lan truyền xuôi từ danh sách đám mây điểm ra các bản đồ dự đoán 3D.

        Args:
            points_list: Danh sách `B` tensor điểm LiDAR dạng `(N_i, 4)`.

        Returns:
            Từ điển đầu ra của `CenterHead` (`hm`, `reg`, `height`, `dim`, `rot`).
        """
        bev = self.encoder(points_list)
        feat = self.backbone(bev)
        return self.head(feat)

    def build_targets(
        self,
        gt_boxes_list: List[torch.Tensor],
        gt_labels_list: List[torch.Tensor],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Tạo nhãn đích heatmap Gaussian và nhãn hồi quy tại tâm vật thể trên lưới `128 × 128`.

        Args:
            gt_boxes_list: Danh sách `B` tensor hộp nhãn dạng `(M_i, 7)` gồm `[x, y, z, w, l, h, yaw]`.
            gt_labels_list: Danh sách `B` tensor chỉ số lớp dạng `(M_i,)`.
            device: Thiết bị tính toán (`cpu` hoặc `cuda`).

        Returns:
            Từ điển chứa `hm`, `reg`, `height`, `dim`, `rot` và mặt nạ `mask` tại các ô có tâm GT.
        """
        B, C, H, W = len(gt_boxes_list), self.num_classes, self.out_h, self.out_w
        hm = torch.zeros((B, C, H, W), device=device)
        reg = torch.zeros((B, 2, H, W), device=device)
        height = torch.zeros((B, 1, H, W), device=device)
        dim = torch.zeros((B, 3, H, W), device=device)
        rot = torch.zeros((B, 2, H, W), device=device)
        mask = torch.zeros((B, 1, H, W), device=device)

        x_min, y_min = self.pc_range[0], self.pc_range[1]
        cell_x = self.voxel_size[0] * self.out_stride
        cell_y = self.voxel_size[1] * self.out_stride

        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )

        for b, (boxes, labels) in enumerate(zip(gt_boxes_list, gt_labels_list)):
            if boxes.numel() == 0:
                continue
            boxes = boxes.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.long)
            for box, cls in zip(boxes, labels):
                c = int(cls.item())
                if c < 0 or c >= C:
                    continue
                fx = (box[0] - x_min) / cell_x
                fy = (box[1] - y_min) / cell_y
                ix, iy = int(torch.floor(fx).item()), int(torch.floor(fy).item())
                if not (0 <= ix < W and 0 <= iy < H):
                    continue

                # Gaussian radius scaled by object BEV footprint
                bw = float(box[3].item()) / cell_x
                bl = float(box[4].item()) / cell_y
                radius = max(2, int(round(0.35 * max(bw, bl))))
                sigma = max(radius / 3.0, 0.5)
                x0, x1 = max(0, ix - radius), min(W, ix + radius + 1)
                y0, y1 = max(0, iy - radius), min(H, iy + radius + 1)
                g = torch.exp(-((xx[y0:y1, x0:x1] - ix) ** 2 + (yy[y0:y1, x0:x1] - iy) ** 2) / (2 * sigma * sigma))
                hm[b, c, y0:y1, x0:x1] = torch.maximum(hm[b, c, y0:y1, x0:x1], g)

                reg[b, 0, iy, ix] = fx - ix
                reg[b, 1, iy, ix] = fy - iy
                height[b, 0, iy, ix] = box[2]
                dim[b, :, iy, ix] = torch.log(box[3:6].clamp(min=0.05))
                rot[b, 0, iy, ix] = torch.sin(box[6])
                rot[b, 1, iy, ix] = torch.cos(box[6])
                mask[b, 0, iy, ix] = 1.0

        return {"hm": hm, "reg": reg, "height": height, "dim": dim, "rot": rot, "mask": mask}

    def compute_loss(
        self,
        preds: Dict[str, torch.Tensor],
        gt_boxes_list: List[torch.Tensor],
        gt_labels_list: List[torch.Tensor],
        reg_weight: float = 0.25,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Tính hàm mất mát Gaussian Focal Loss cho heatmap cộng L1 có trọng số cho các nhánh hồi quy.

        Args:
            preds: Từ điển tensor dự đoán từ `forward()`.
            gt_boxes_list: Danh sách hộp nhãn 3D hệ LiDAR của lô.
            gt_labels_list: Danh sách chỉ số lớp nhãn của lô.
            reg_weight: Trọng số của thành phần hồi quy L1.

        Returns:
            Cặp `(loss_tensor, stats_dict)` gồm tổng loss và các thành phần `hm_loss`, `reg_loss`.
        """
        device = preds["hm"].device
        tgt = self.build_targets(gt_boxes_list, gt_labels_list, device)

        # Modified Gaussian focal loss (CenterNet / CenterPoint)
        p = torch.sigmoid(preds["hm"].float()).clamp(1e-4, 1.0 - 1e-4)
        gt_hm = tgt["hm"]
        pos = gt_hm.eq(1.0).float()
        neg = gt_hm.lt(1.0).float()
        neg_w = torch.pow(1.0 - gt_hm, 4.0)

        pos_loss = -torch.log(p) * torch.pow(1.0 - p, 2.0) * pos
        neg_loss = -torch.log(1.0 - p) * torch.pow(p, 2.0) * neg_w * neg
        n_pos = pos.sum().clamp(min=1.0)
        hm_loss = (pos_loss.sum() + neg_loss.sum()) / n_pos

        m = tgt["mask"]
        n_reg = m.sum().clamp(min=1.0)
        reg_loss = (
            F.l1_loss(preds["reg"].float() * m, tgt["reg"] * m, reduction="sum")
            + F.l1_loss(preds["height"].float() * m, tgt["height"] * m, reduction="sum")
            + F.l1_loss(preds["dim"].float() * m, tgt["dim"] * m, reduction="sum")
            + F.l1_loss(preds["rot"].float() * m, tgt["rot"] * m, reduction="sum")
        ) / n_reg

        total = hm_loss + reg_weight * reg_loss
        return total, {"loss": float(total.item()), "hm_loss": float(hm_loss.item()), "reg_loss": float(reg_loss.item())}

    @torch.no_grad()
    def decode(
        self,
        preds: Dict[str, torch.Tensor],
        score_thr: float = 0.10,
        max_per_frame: int = 200,
        nms_dist_m: float = 1.0,
    ) -> List[Dict[str, torch.Tensor]]:
        """Giải mã bản đồ BEV thành danh sách hộp 3D hệ LiDAR sau lọc cực đại cục bộ và circle NMS.

        Mặc định giữ `score_thr = 0.10` để không làm mất các box bất định (`0.20–0.50`)
        mà miner không nhìn nhãn cần dùng ở tín hiệu R1′.

        Args:
            preds: Từ điển tensor dự đoán từ `forward()`.
            score_thr: Ngưỡng độ tin cậy tối thiểu để giữ lại dự đoán.
            max_per_frame: Số lượng hộp tối đa giữ lại cho mỗi frame sau NMS.
            nms_dist_m: Bán kính loại trùng tâm BEV theo từng lớp (mét).

        Returns:
            Danh sách `B` từ điển, mỗi phần tử chứa `boxes (K, 7)`, `scores (K,)` và `labels (K,)`.
        """
        hm = torch.sigmoid(preds["hm"].float())
        keep = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1) == hm
        hm = hm * keep.float()

        B, C, H, W = hm.shape
        x_min, y_min = self.pc_range[0], self.pc_range[1]
        cell_x = self.voxel_size[0] * self.out_stride
        cell_y = self.voxel_size[1] * self.out_stride

        outputs = []
        for b in range(B):
            scores_flat = hm[b].view(-1)
            k = min(max_per_frame * 2, scores_flat.numel())
            top_scores, top_inds = torch.topk(scores_flat, k)
            valid = top_scores >= score_thr
            top_scores = top_scores[valid]
            top_inds = top_inds[valid]

            if top_scores.numel() == 0:
                empty = torch.zeros((0, 7), device=hm.device)
                outputs.append({"boxes": empty, "scores": top_scores, "labels": top_inds.long()})
                continue

            cls_ids = top_inds // (H * W)
            rem = top_inds % (H * W)
            iy = rem // W
            ix = rem % W

            dx = preds["reg"][b, 0, iy, ix].float()
            dy = preds["reg"][b, 1, iy, ix].float()
            xs = x_min + (ix.float() + dx) * cell_x
            ys = y_min + (iy.float() + dy) * cell_y
            zs = preds["height"][b, 0, iy, ix].float()
            dims = torch.exp(preds["dim"][b, :, iy, ix].float().clamp(-3.0, 3.0)).t()
            sin_y = preds["rot"][b, 0, iy, ix].float()
            cos_y = preds["rot"][b, 1, iy, ix].float()
            yaws = torch.atan2(sin_y, cos_y)

            boxes = torch.stack([xs, ys, zs, dims[:, 0], dims[:, 1], dims[:, 2], yaws], dim=1)

            # Class-wise BEV center-distance NMS (circle NMS)
            kept_idx = []
            for c_id in cls_ids.unique():
                c_mask = torch.where(cls_ids == c_id)[0]
                c_xy = boxes[c_mask, :2]
                suppressed = torch.zeros(c_mask.numel(), dtype=torch.bool, device=hm.device)
                for i in range(c_mask.numel()):
                    if suppressed[i]:
                        continue
                    kept_idx.append(int(c_mask[i].item()))
                    if i + 1 < c_mask.numel():
                        dists = torch.norm(c_xy[i + 1 :] - c_xy[i], dim=1)
                        suppressed[i + 1 :] |= dists < nms_dist_m

            kept_t = torch.tensor(kept_idx, device=hm.device, dtype=torch.long)
            order = torch.argsort(top_scores[kept_t], descending=True)[:max_per_frame]
            final_idx = kept_t[order]
            outputs.append(
                {
                    "boxes": boxes[final_idx],
                    "scores": top_scores[final_idx],
                    "labels": cls_ids[final_idx].long(),
                }
            )
        return outputs
