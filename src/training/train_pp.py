"""Bộ huấn luyện thuần PyTorch cho `PointPillarsCenterNet`, tự động lưu checkpoint mỗi epoch lên Drive."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.training.pointpillars import PointPillarsCenterNet


def set_seed(seed: int) -> None:
    """Cố định hạt giống ngẫu nhiên cho Python, NumPy và PyTorch (CPU/CUDA) để tái lập thực nghiệm.

    Args:
        seed: Giá trị hạt giống số nguyên.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    meta: Dict[str, object],
) -> None:
    """Lưu trạng thái mô hình, bộ tối ưu, lịch học và AMP scaler ra tệp `.pth`.

    Args:
        path: Đường dẫn tệp checkpoint đầu ra.
        epoch: Số thứ tự epoch vừa hoàn tất.
        model: Mô hình PyTorch đang huấn luyện.
        optimizer: Bộ tối ưu AdamW.
        scheduler: Bộ điều chỉnh tốc độ học OneCycleLR.
        scaler: Bộ tỷ lệ gradient AMP (`GradScaler`).
        meta: Từ điển metadata của lượt chạy (`MODEL_RUN`).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "meta": meta,
        },
        str(path),
    )


def train_model(
    dataset,
    collate_fn,
    run_dir: str | Path,
    epochs: int = 1,
    batch_size: int = 4,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    num_workers: int = 2,
    resume_ckpt: Optional[str | Path] = None,
    meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Huấn luyện `PointPillarsCenterNet`, ghi log CSV và lưu `checkpoint_epoch_{e}.pth` sau mỗi epoch.

    Args:
        dataset: Dataset huấn luyện trả về `points`, `gt_boxes`, `gt_labels`.
        collate_fn: Hàm gom lô đám mây điểm.
        run_dir: Thư mục lưu checkpoint, `train_log.csv` và `run_meta.json`.
        epochs: Tổng số epoch mục tiêu.
        batch_size: Kích thước mỗi lô.
        lr: Tốc độ học cực đại của OneCycleLR.
        weight_decay: Hệ số suy giảm trọng số cho AdamW.
        seed: Hạt giống ngẫu nhiên.
        num_workers: Số luồng đọc dữ liệu song song.
        resume_ckpt: Đường dẫn checkpoint cần tiếp tục huấn luyện (nếu Colab bị ngắt).
        meta: Metadata bổ sung ghi vào `run_meta.json` (nhánh, dataset, giấy phép).

    Returns:
        Từ điển chứa `run_dir`, lịch sử loss `history` và đường dẫn checkpoint cuối `last_ckpt`.
    """
    set_seed(seed)
    run_path = Path(run_dir)
    ckpt_dir = run_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=use_amp,
        drop_last=False,
    )

    model = PointPillarsCenterNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=0.3,
        div_factor=10.0,
        final_div_factor=100.0,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    if resume_ckpt is not None:
        ckpt = torch.load(str(resume_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        sched_state = ckpt.get("scheduler_state")
        if sched_state is not None and sched_state.get("total_steps") == total_steps:
            scheduler.load_state_dict(sched_state)
        else:
            # Total epochs changed (e.g. extending a smoke test) — advance fresh schedule to resume step
            done_steps = min(int(ckpt["epoch"]) * len(loader), total_steps - 1)
            scheduler.last_epoch = done_steps
        if ckpt.get("scaler_state") is not None and use_amp:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"Resumed from {resume_ckpt} -> starting at epoch {start_epoch}/{epochs}")

    run_meta = dict(meta or {})
    run_meta.update(
        {
            "architecture": "PointPillarsCenterNet (Pure PyTorch)",
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "n_train_frames": len(dataset),
            "device": str(device),
        }
    )
    (run_path / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    log_file = run_path / "train_log.csv"
    write_header = not log_file.exists()
    history: List[Dict[str, float]] = []

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0 = time.time()
        sum_loss = sum_hm = sum_reg = 0.0
        n_batches = 0

        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(batch["points"])
                loss, stats = model.compute_loss(preds, batch["gt_boxes"], batch["gt_labels"])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale and scheduler.last_epoch + 1 < scheduler.total_steps:
                scheduler.step()

            sum_loss += stats["loss"]
            sum_hm += stats["hm_loss"]
            sum_reg += stats["reg_loss"]
            n_batches += 1

        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "loss": round(sum_loss / max(1, n_batches), 4),
            "hm_loss": round(sum_hm / max(1, n_batches), 4),
            "reg_loss": round(sum_reg / max(1, n_batches), 4),
            "seconds": round(elapsed, 2),
        }
        history.append(row)

        ckpt_path = ckpt_dir / f"checkpoint_epoch_{epoch}.pth"
        save_checkpoint(ckpt_path, epoch, model, optimizer, scheduler, scaler, run_meta)

        with open(log_file, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "loss", "hm_loss", "reg_loss", "seconds"])
            if write_header:
                w.writeheader()
                write_header = False
            w.writerow(row)

        print(
            f"[Epoch {epoch}/{epochs}] loss={row['loss']:.4f} "
            f"(hm={row['hm_loss']:.4f}, reg={row['reg_loss']:.4f}) | {elapsed:.1f}s | saved {ckpt_path.name}"
        )

    return {"run_dir": str(run_path), "history": history, "last_ckpt": str(ckpt_dir / f"checkpoint_epoch_{epochs}.pth")}


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Điểm vào CLI huấn luyện `PointPillarsCenterNet` trên nuScenes từ dòng lệnh.

    Args:
        argv: Danh sách tham số dòng lệnh tuỳ chọn (mặc định đọc từ `sys.argv`).
    """
    p = argparse.ArgumentParser(description="Train Pure-PyTorch PointPillarsCenterNet on nuScenes")
    p.add_argument("--dataroot", required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--tokens_file", default=None, help="Optional txt/json file of sample_tokens to train on")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--resume", default=None)
    args = p.parse_args(argv)

    from nuscenes.nuscenes import NuScenes
    from src.training.nuscenes_loader import NuScenesLidarDataset, collate_lidar_batch

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    tokens = None
    if args.tokens_file:
        tf = Path(args.tokens_file)
        if tf.suffix == ".json":
            tokens = json.loads(tf.read_text(encoding="utf-8"))
        else:
            tokens = [line.strip() for line in tf.read_text(encoding="utf-8").splitlines() if line.strip()]

    ds = NuScenesLidarDataset(nusc, args.dataroot, sample_tokens=tokens, augment=args.augment)
    train_model(
        dataset=ds,
        collate_fn=collate_lidar_batch,
        run_dir=args.run_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        num_workers=args.workers,
        resume_ckpt=args.resume,
        meta={"version": args.version, "tokens_file": args.tokens_file},
    )


if __name__ == "__main__":
    main()
