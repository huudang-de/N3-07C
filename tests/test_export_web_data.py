"""Kiểm thử G5: xuất tệp frames.json thật từ kết quả G1–G3 cho web/demo.html."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from src.eval.export_web_data import export_web_frames_json


def test_export_web_frames_json():
    """Xác nhận `export_web_frames_json` tạo đúng cấu trúc JSON thật (frames, GT, CODA, preds, metrics)."""
    fm = pd.DataFrame(
        [
            {"sample_token": "t1", "scene_name": "scene-0001", "location": "boston-seaport", "local_hour": 22},
            {"sample_token": "t2", "scene_name": "scene-0002", "location": "singapore-onenorth", "local_hour": 14},
        ]
    )
    gt = pd.DataFrame([{"sample_token": "t1", "tag_code": "R1_RARE_CLASS", "strength": 0.9, "evidence": "animal x1"}])
    coda = pd.DataFrame([{"coda_image_id": "c1", "sample_token": "t1", "n_corner_objects": 2, "corner_categories": "animal"}])
    sig = pd.DataFrame(
        [
            {"sample_token": "t1", "n_pred": 12, "n_rare_pred": 1, "n_uncertain_pred": 2, "n_unmatched_clusters": 3, "n_far_sparse_pred": 1, "near_noise_ratio": 0.15},
            {"sample_token": "t2", "n_pred": 5, "n_rare_pred": 0, "n_uncertain_pred": 0, "n_unmatched_clusters": 0, "n_far_sparse_pred": 0, "near_noise_ratio": 0.01},
        ]
    )
    ms = pd.DataFrame(
        [
            {"sample_token": "t1", "s_r1": 0.8, "s_r2": 0.5, "s_r3": 0.0, "s_r4": 0.75, "rarity_score": 1.9, "rank": 1},
            {"sample_token": "t2", "s_r1": 0.0, "s_r2": 0.0, "s_r3": 0.0, "s_r4": 0.0, "rarity_score": 0.0, "rank": 2},
        ]
    )
    preds = pd.DataFrame(
        [{"sample_token": "t1", "class_name": "bicycle", "score": 0.42, "x": 12.0, "y": -4.0, "w": 0.6, "l": 1.7, "yaw": 0.1, "distance_m": 12.6, "pts_in_box": 18}]
    )
    obj_gt = pd.DataFrame([{"sample_token": "t1", "category_name": "animal"}])
    mm = pd.DataFrame(
        [{"selector": "miner", "gt_source": "nuscenes", "tag_code": "ANY", "k": 50, "n_hits": 40, "n_gt_total": 100, "precision_at_k": 0.8, "recall_at_k": 0.4, "rare_per_hour": 80.0}]
    )

    with tempfile.TemporaryDirectory() as tmp:
        out_p = Path(tmp) / "frames.json"
        info = export_web_frames_json(fm, gt, coda, sig, ms, preds, obj_gt, out_p, mining_metrics=mm, max_top_frames=1, max_baseline_frames=1)
        assert out_p.exists() and info["n_exported"] >= 1
        data = json.loads(out_p.read_text(encoding="utf-8"))
        assert data["mode"] == "real_colab"
        assert data["frames"][0]["token"] == "t1"
        assert data["frames"][0]["isCoda"] is True
        assert data["frames"][0]["gt"]["R1"] == "animal x1"
        assert len(data["frames"][0]["preds"]) == 1
        assert len(data["mining_metrics"]) == 1


if __name__ == "__main__":
    test_export_web_frames_json()
    print("ALL G5 WEB EXPORT TESTS PASSED!")
