"""Kiểm thử G2 + G3: chống vòng lặp bằng AST, thống kê point cloud, đa dạng Δt ≥ 3 s, chỉ số Lớp A và nhánh G4."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.eval_layer_a import build_g4_train_subsets, calibrate_weights_on_calib, compute_layer_a_metrics
from src.mining.label_based_miner import score_and_rank_from_gt
from src.mining.label_free_miner import build_frame_signals, rank_with_diversity, score_signals
from src.training.infer_pp import compute_pc_frame_stats

ROOT = Path(__file__).resolve().parents[1]


def test_anti_circularity_no_gt_references():
    """Xác nhận bằng AST rằng `label_free_miner.py` và `infer_pp.py` không tham chiếu bất kỳ bảng GT/nhãn nào."""
    forbidden = [
        "gt_tag",
        "object_gt",
        "sample_annotation",
        "scene_description",
        "coda_match",
        "class_stat",
        "is_rare_class",
    ]
    for rel in ["src/mining/label_free_miner.py", "src/training/infer_pp.py"]:
        src_text = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        # Check every identifier and string constant in the AST
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id.lower() not in forbidden, f"Forbidden GT identifier {node.id} in {rel}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                for bad in forbidden:
                    assert bad not in low, f"Forbidden GT string '{bad}' in {rel}"


def test_pc_frame_stats_rain_and_unmatched_cluster():
    """Xác nhận `compute_pc_frame_stats` đếm đúng cụm điểm lạ ngoài box và tăng tỉ lệ nhiễu gần khi có mưa."""
    # Base points far away + 1 cluster at (10.5, 0.5, 0.5) of 12 points inside grid cell (10, 0)
    rng = np.random.default_rng(7)
    cluster = np.column_stack([10.5 + rng.uniform(-0.2, 0.2, 12), 0.5 + rng.uniform(-0.2, 0.2, 12), np.full(12, 0.5), np.ones(12)])
    bg = np.column_stack([rng.uniform(20, 35, 100), rng.uniform(10, 25, 100), np.full(100, -1.6), np.ones(100)])
    pts = np.vstack([cluster, bg]).astype(np.float32)

    # Without any predicted box covering (10.5, 0.5), should find 1 unmatched cluster
    st_no_box = compute_pc_frame_stats(pts, np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32))
    assert st_no_box["n_unmatched_clusters"] >= 1
    assert st_no_box["near_noise_ratio"] == 0.0

    # With a confident box covering (10.5, 0.5), unmatched cluster drops to 0
    box = np.array([[10.5, 0.5, 0.5, 1.5, 2.0, 1.5, 0.0]], dtype=np.float32)
    st_covered = compute_pc_frame_stats(pts, box, np.array([0.85], dtype=np.float32))
    assert st_covered["n_unmatched_clusters"] == 0

    # Adding 20 close points within 2m above ground raises near_noise_ratio > 0
    rain_pts = np.column_stack([rng.uniform(1.0, 2.0, 20), rng.uniform(-0.5, 0.5, 20), np.full(20, 0.0), np.ones(20)]).astype(np.float32)
    st_rain = compute_pc_frame_stats(np.vstack([pts, rain_pts]), box, np.array([0.85], dtype=np.float32))
    assert st_rain["near_noise_ratio"] > 0.10


def test_rank_with_diversity_time_gap_and_scene_penalty():
    """Xác nhận `rank_with_diversity` hoãn các frame cùng `scene` cách nhau dưới 3 giây và áp phạt trùng `scene`."""
    # 6 frames in scene_A spaced 0.5s apart (high scores) + 2 frames in scene_B (slightly lower score)
    fm = pd.DataFrame(
        [
            {"sample_token": f"a{i}", "scene_token": "scene_A", "timestamp": 1_000_000_000 + i * 500_000}
            for i in range(6)
        ]
        + [
            {"sample_token": "b0", "scene_token": "scene_B", "timestamp": 2_000_000_000},
            {"sample_token": "b1", "scene_token": "scene_B", "timestamp": 2_005_000_000},
        ]
    )
    scored = pd.DataFrame(
        [
            {"miner_run_id": "m", "sample_token": f"a{i}", "rarity_score": 2.0 - 0.01 * i}
            for i in range(6)
        ]
        + [
            {"miner_run_id": "m", "sample_token": "b0", "rarity_score": 1.8},
            {"miner_run_id": "m", "sample_token": "b1", "rarity_score": 1.75},
        ]
    )
    ranked = rank_with_diversity(scored, fm, scene_penalty=0.85, min_time_gap_sec=3.0, top_k=3)
    top3 = ranked["sample_token"].tolist()
    # a0 is picked first; a1..a5 are within 2.5s of a0 so all deferred! Next must be b0, b1 (5s apart)!
    assert top3 == ["a0", "b0", "b1"], f"Expected ['a0', 'b0', 'b1'], got {top3}"


def test_layer_a_metrics_and_g4_subsets():
    """Xác nhận công thức Precision@K, Recall@K (nuScenes & CODA), Rare/hour và 3 nhánh G4 có cùng kích thước."""
    # 10 pool frames: f0..f3 are GT rare (f0, f1 also CODA), f4..f9 are non-rare
    pool_tokens = [f"f{i}" for i in range(10)]
    ranked_miner = [f"f{i}" for i in range(10)]  # Perfect miner places all 4 rare frames first
    gt_tag = pd.DataFrame(
        [
            {"sample_token": "f0", "tag_code": "R1_RARE_CLASS", "strength": 0.9, "evidence": "animal"},
            {"sample_token": "f1", "tag_code": "R2_FAR_SPARSE", "strength": 0.8, "evidence": "far"},
            {"sample_token": "f2", "tag_code": "R3_CROWDED", "strength": 0.9, "evidence": "crowd"},
            {"sample_token": "f3", "tag_code": "R4_WEATHER_NIGHT", "strength": 0.7, "evidence": "night"},
        ]
    )
    coda_match = pd.DataFrame(
        [
            {"coda_image_id": "c0", "sample_token": "f0", "n_corner_objects": 2, "corner_categories": "animal"},
            {"coda_image_id": "c1", "sample_token": "f1", "n_corner_objects": 1, "corner_categories": "debris"},
        ]
    )
    # K=4, t_review=36s -> review_hours = 4*36/3600 = 0.04h; miner_runtime = 36s = 0.01h -> total = 0.05h
    m = compute_layer_a_metrics(
        ranked_pool_tokens=ranked_miner,
        pool_tokens_all=pool_tokens,
        gt_tag=gt_tag,
        coda_match=coda_match,
        k_values=[4],
        t_review_sec=36.0,
        miner_runtime_sec=36.0,
        baseline_seed=99,
    )
    miner_any = m[(m["selector"] == "miner") & (m["tag_code"] == "ANY") & (m["k"] == 4)].iloc[0]
    assert miner_any["precision_at_k"] == 1.0
    assert miner_any["recall_at_k"] == 1.0
    assert abs(miner_any["rare_per_hour"] - (4.0 / 0.05)) < 1e-2

    miner_coda = m[(m["selector"] == "miner") & (m["gt_source"] == "coda") & (m["k"] == 4)].iloc[0]
    assert miner_coda["recall_at_k"] == 1.0

    # Test G4 equal-size subset construction
    n0 = ["n0_0", "n0_1", "n0_2"]
    fm_pool = pd.DataFrame(
        [{"sample_token": t, "scene_token": f"sc_{i}", "timestamp": i * 10_000_000} for i, t in enumerate(pool_tokens)]
    )
    lb = score_and_rank_from_gt(fm_pool, gt_tag, {"R1": 1.0, "R2": 0.8, "R3": 0.6, "R4": 0.7})
    subsets = build_g4_train_subsets(n0, pool_tokens, lb["sample_token"].tolist(), ranked_miner, m_select=4)
    assert len(subsets["A"]) == 3
    assert len(subsets["A_plus"]) == len(subsets["B"]) == len(subsets["C"]) == 7
    assert len(set(subsets["B"])) == 7 and len(set(subsets["C"])) == 7


def test_signal_pipeline_and_calibration():
    """Xác nhận chuỗi `build_frame_signals` → `score_signals` → `calibrate_weights_on_calib` chạy đúng thứ hạng."""
    fm = pd.DataFrame(
        [
            {"sample_token": f"f{i}", "scene_token": f"sc{i}", "timestamp": i * 5_000_000, "local_hour": 22 if i < 2 else 14}
            for i in range(6)
        ]
    )
    preds = pd.DataFrame(
        [
            {"sample_token": "f0", "class_name": "bicycle", "score": 0.35, "distance_m": 45.0, "pts_in_box": 3},
            {"sample_token": "f1", "class_name": "car", "score": 0.85, "distance_m": 15.0, "pts_in_box": 80},
        ]
    )
    pc = pd.DataFrame(
        [{"sample_token": f"f{i}", "near_noise_ratio": 0.2 if i == 0 else 0.01, "n_unmatched_clusters": 4 if i == 0 else 0} for i in range(6)]
    )
    m_cfg = {"weights": {"R1": 1.0, "R2": 0.8, "R3": 0.6, "R4": 0.7}, "multi_tag_bonus_beta": 0.3}
    sig = build_frame_signals(fm, preds, pc, m_cfg)
    scored = score_signals(sig, m_cfg)
    assert scored.loc[scored["sample_token"] == "f0", "rarity_score"].iloc[0] > scored.loc[scored["sample_token"] == "f5", "rarity_score"].iloc[0]

    gt = pd.DataFrame([{"sample_token": "f0", "tag_code": "R1_RARE_CLASS", "strength": 1.0, "evidence": "rare"}])
    w_best, b_best, p_best = calibrate_weights_on_calib(sig, fm, gt, m_cfg, k_opt=2)
    assert p_best >= 0.5 and set(w_best.keys()) == {"R1", "R2", "R3", "R4"}


if __name__ == "__main__":
    test_anti_circularity_no_gt_references()
    test_pc_frame_stats_rain_and_unmatched_cluster()
    test_rank_with_diversity_time_gap_and_scene_penalty()
    test_layer_a_metrics_and_g4_subsets()
    test_signal_pipeline_and_calibration()
    print("ALL G2+G3 MINING & LAYER-A TESTS PASSED!")
