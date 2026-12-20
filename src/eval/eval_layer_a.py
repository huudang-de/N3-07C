"""G3 — Đánh giá Lớp A: Precision@K, Recall@K (nuScenes GT & CODA), Rare/hour, hiệu chỉnh `calib` và chia nhánh G4."""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.mining.label_free_miner import rank_with_diversity, score_signals

GT_TAGS = ("R1_RARE_CLASS", "R2_FAR_SPARSE", "R3_CROWDED", "R4_WEATHER_NIGHT")


def _gt_sets_for_pool(
    pool_set: Set[str],
    gt_tag: pd.DataFrame,
    coda_match: pd.DataFrame,
) -> Dict[Tuple[str, str], Set[str]]:
    sets: Dict[Tuple[str, str], Set[str]] = {}
    pool_gt = gt_tag[gt_tag["sample_token"].isin(pool_set)] if len(gt_tag) else gt_tag
    sets[("nuscenes", "ANY")] = set(pool_gt["sample_token"].unique()) if len(pool_gt) else set()
    for tag in GT_TAGS:
        sub = pool_gt[pool_gt["tag_code"] == tag] if len(pool_gt) else pool_gt
        sets[("nuscenes", tag)] = set(sub["sample_token"].unique()) if len(sub) else set()
    pool_coda = coda_match[coda_match["sample_token"].isin(pool_set)] if len(coda_match) else coda_match
    sets[("coda", "CODA_CORNER")] = set(pool_coda["sample_token"].unique()) if len(pool_coda) else set()
    return sets


def compute_layer_a_metrics(
    ranked_pool_tokens: Sequence[str],
    pool_tokens_all: Sequence[str],
    gt_tag: pd.DataFrame,
    coda_match: pd.DataFrame,
    k_values: Sequence[int] = (50, 100, 500),
    t_review_sec: float = 25.0,
    miner_runtime_sec: float = 0.0,
    baseline_seed: int = 99,
    miner_run_id: str = "miner_lf_v1",
) -> pd.DataFrame:
    """Tính bảng chỉ số Lớp A so sánh Baseline ngẫu nhiên với Pilot Miner trên tập `pool`.

    Args:
        ranked_pool_tokens: Danh sách `sample_token` của `pool` đã xếp hạng bởi miner không nhìn nhãn.
        pool_tokens_all: Toàn bộ `sample_token` của tập `pool`.
        gt_tag: Bảng Ground Truth `GT_TAG` (R1–R4).
        coda_match: Bảng đối chiếu ngoài `CODA_MATCH`.
        k_values: Các mốc `K` cần đánh giá (vd 50, 100, 500).
        t_review_sec: Thời gian duyệt trung bình mỗi frame (giây), đo từ `HUMAN_AUDIT`.
        miner_runtime_sec: Tổng thời gian chạy suy luận và xếp hạng miner (giây).
        baseline_seed: Seed cố định của bộ chọn ngẫu nhiên baseline.
        miner_run_id: Mã định danh lượt chạy miner.

    Returns:
        Bảng `MINING_METRIC` chứa `precision_at_k`, `recall_at_k`, `rare_per_hour` theo nguồn và loại tag.
    """
    pool_list = list(pool_tokens_all)
    pool_set = set(pool_list)
    n_pool = len(pool_list)

    rng = np.random.default_rng(baseline_seed)
    baseline_order = [pool_list[int(i)] for i in rng.permutation(n_pool)]
    miner_order = [t for t in ranked_pool_tokens if t in pool_set]

    gt_sets = _gt_sets_for_pool(pool_set, gt_tag, coda_match)
    valid_ks = sorted(set(min(int(k), n_pool) for k in k_values if n_pool > 0))

    rows: List[Dict[str, Any]] = []
    for k in valid_ks:
        if k <= 0:
            continue
        review_hours = (k * float(t_review_sec)) / 3600.0
        miner_total_hours = (float(miner_runtime_sec) / 3600.0) + review_hours

        for selector, order, hours in (
            ("random", baseline_order, review_hours),
            ("miner", miner_order, miner_total_hours),
        ):
            top_k = order[:k]
            top_k_set = set(top_k)
            for (gt_source, tag_code), pos_set in gt_sets.items():
                n_hits = len(top_k_set & pos_set)
                n_gt_total = len(pos_set)
                prec = n_hits / float(k)
                rec = (n_hits / float(n_gt_total)) if n_gt_total > 0 else 0.0
                rph = (n_hits / hours) if hours > 0 else 0.0
                rows.append(
                    {
                        "miner_run_id": miner_run_id,
                        "selector": selector,
                        "gt_source": gt_source,
                        "tag_code": tag_code,
                        "k": int(k),
                        "n_hits": int(n_hits),
                        "n_gt_total": int(n_gt_total),
                        "precision_at_k": round(prec, 4),
                        "recall_at_k": round(rec, 4),
                        "rare_per_hour": round(rph, 2),
                    }
                )
    return pd.DataFrame(rows)


def calibrate_weights_on_calib(
    calib_signals: pd.DataFrame,
    calib_meta: pd.DataFrame,
    gt_tag: pd.DataFrame,
    miner_cfg: Dict[str, Any],
    k_opt: int = 100,
) -> Tuple[Dict[str, float], float, float]:
    """Tinh chỉnh bộ trọng số `(w_R1..w_R4, beta)` chỉ trên tập `calib` nhằm tối ưu `Precision@k_opt`.

    Args:
        calib_signals: Bảng `FRAME_SIGNAL` của tập `calib`.
        calib_meta: Bảng `FRAME_META` của tập `calib`.
        gt_tag: Bảng `GT_TAG` (chỉ đối chiếu trên phần `calib`, không đụng `pool`).
        miner_cfg: Phần cấu hình `miner` trong `config.yaml`.
        k_opt: Ngưỡng K dùng để tối ưu Precision trên `calib`.

    Returns:
        Bộ 3 giá trị `(best_weights, best_beta, best_calib_precision)`.
    """
    calib_tokens = set(calib_meta["sample_token"].tolist())
    gt_any = set(gt_tag.loc[gt_tag["sample_token"].isin(calib_tokens), "sample_token"].unique()) if len(gt_tag) else set()
    k_eff = min(int(k_opt), len(calib_meta))
    if k_eff == 0 or not gt_any:
        return dict(miner_cfg["weights"]), float(miner_cfg.get("multi_tag_bonus_beta", 0.3)), 0.0

    # Compact, disciplined candidate set (default + focused emphasis variants)
    candidates = [
        ({"R1": 1.0, "R2": 0.8, "R3": 0.6, "R4": 0.7}, 0.3),
        ({"R1": 1.2, "R2": 0.8, "R3": 0.6, "R4": 1.0}, 0.3),
        ({"R1": 1.0, "R2": 1.0, "R3": 0.8, "R4": 1.2}, 0.4),
        ({"R1": 0.8, "R2": 0.6, "R3": 0.8, "R4": 1.2}, 0.3),
        ({"R1": 1.4, "R2": 0.6, "R3": 0.5, "R4": 0.8}, 0.2),
        ({"R1": 1.0, "R2": 1.2, "R3": 0.8, "R4": 0.8}, 0.3),
        ({"R1": 0.6, "R2": 0.6, "R3": 0.6, "R4": 1.4}, 0.2),
    ]
    sc_pen = float(miner_cfg.get("scene_diversity_penalty", 0.85))
    dt_gap = float(miner_cfg.get("min_time_gap_sec", 3.0))

    best_w, best_b, best_p = candidates[0][0], candidates[0][1], -1.0
    for w, beta in candidates:
        scored = score_signals(calib_signals, miner_cfg, weights=w, beta=beta, ref_signals=calib_signals)
        ranked = rank_with_diversity(scored, calib_meta, scene_penalty=sc_pen, min_time_gap_sec=dt_gap, top_k=k_eff)
        hits = len(set(ranked["sample_token"].tolist()[:k_eff]) & gt_any)
        prec = hits / float(k_eff)
        if prec > best_p:
            best_p, best_w, best_b = prec, dict(w), float(beta)
    return best_w, best_b, round(best_p, 4)


def build_g4_train_subsets(
    n0_tokens: Sequence[str],
    pool_tokens: Sequence[str],
    ranked_label_based: Sequence[str],
    ranked_label_free: Sequence[str],
    m_select: int = 2000,
    baseline_seed: int = 99,
) -> Dict[str, List[str]]:
    """Tạo danh sách token huấn luyện cùng kích thước `N0 + M` cho các nhánh A, A+, B, C ở G4.

    Args:
        n0_tokens: Danh sách token chung của tập `n0` (`N0` frame).
        pool_tokens: Toàn bộ token của tập `pool`.
        ranked_label_based: Danh sách token `pool` xếp hạng theo nhãn (cho Nhánh B).
        ranked_label_free: Danh sách token `pool` xếp hạng không nhìn nhãn (cho Nhánh C).
        m_select: Số frame `M` bổ sung từ `pool`.
        baseline_seed: Seed cố định để bốc `M` frame ngẫu nhiên cho Nhánh A+.

    Returns:
        Từ điển ánh xạ tên nhánh (`A`, `A_plus`, `B`, `C`) sang danh sách `sample_token`.
    """
    n0 = list(dict.fromkeys(n0_tokens))
    n0_set = set(n0)
    pool = [t for t in dict.fromkeys(pool_tokens) if t not in n0_set]
    pool_set = set(pool)
    m_eff = min(int(m_select), len(pool))

    rng = np.random.default_rng(baseline_seed)
    m_random = [pool[int(i)] for i in rng.permutation(len(pool))[:m_eff]]
    m_label_based = [t for t in ranked_label_based if t in pool_set][:m_eff]
    m_label_free = [t for t in ranked_label_free if t in pool_set][:m_eff]

    assert len(m_random) == len(m_label_based) == len(m_label_free) == m_eff, "Branch sizes mismatch!"
    return {
        "A": n0,
        "A_plus": n0 + m_random,
        "B": n0 + m_label_based,
        "C": n0 + m_label_free,
    }
