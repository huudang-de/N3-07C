"""G3 Label-Free Miner: Extract FRAME_SIGNAL, compute rarity scores, and rank with diversity.

STRICT ANTI-CIRCULARITY GUARANTEE (BR-04):
This module ONLY reads sensor/time metadata (FRAME_META), model predictions (PREDICTION),
and point-cloud statistics (pc_stats). It NEVER reads ground truth, labels, or descriptions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def build_frame_signals(
    frame_meta: pd.DataFrame,
    predictions: pd.DataFrame,
    pc_stats: pd.DataFrame,
    miner_cfg: Dict[str, Any],
    model_run_id: str = "model_A",
) -> pd.DataFrame:
    """Aggregate box-level predictions + point cloud stats into per-frame FRAME_SIGNAL."""
    unc_lo, unc_hi = miner_cfg.get("uncertain_score_range", [0.20, 0.50])
    unc_mid = 0.5 * (float(unc_lo) + float(unc_hi))
    unc_half = max(1e-6, 0.5 * (float(unc_hi) - float(unc_lo)))
    crowd_thr = float(miner_cfg.get("pred_crowd_score_min", 0.30))
    rare_10 = set(miner_cfg.get("rare_in_10_classes", ["construction_vehicle", "bicycle", "motorcycle", "trailer", "bus"]))
    far_dist = float(miner_cfg.get("far_distance_m", 40.0))
    far_min_pts = int(miner_cfg.get("far_min_pts", 1))
    far_max_pts = int(miner_cfg.get("far_max_pts", 5))

    # Index pc_stats by sample_token
    pc_map: Dict[str, Tuple[float, int]] = {}
    if len(pc_stats) > 0:
        for row in pc_stats.itertuples(index=False):
            pc_map[row.sample_token] = (float(row.near_noise_ratio), int(row.n_unmatched_clusters))

    # Group predictions by sample_token
    pred_groups = {tok: grp for tok, grp in predictions.groupby("sample_token")} if len(predictions) > 0 else {}

    rows: List[Dict[str, Any]] = []
    for fm in frame_meta.itertuples(index=False):
        tok = fm.sample_token
        near_noise, n_unmatched = pc_map.get(tok, (0.0, 0))
        grp = pred_groups.get(tok)

        if grp is None or len(grp) == 0:
            n_pred = n_rare = n_unc = n_fs = 0
            max_unc = 0.0
        else:
            scores = grp["score"].to_numpy(dtype=np.float64)
            classes = grp["class_name"].tolist()
            dists = grp["distance_m"].to_numpy(dtype=np.float64)
            pts = grp["pts_in_box"].to_numpy(dtype=np.int64)

            n_pred = int(np.sum(scores >= crowd_thr))
            n_rare = int(sum(1 for c, sc in zip(classes, scores) if c in rare_10 and sc >= unc_lo))
            unc_mask = (scores >= unc_lo) & (scores <= unc_hi)
            n_unc = int(np.sum(unc_mask))
            if n_unc > 0:
                # Day 19 rule: Max aggregation for frame uncertainty (1 - |score - mid| / half)
                unc_vals = 1.0 - np.abs(scores[unc_mask] - unc_mid) / unc_half
                max_unc = float(np.max(unc_vals))
            else:
                max_unc = 0.0

            fs_mask = (dists > far_dist) & (pts >= far_min_pts) & (pts <= far_max_pts)
            n_fs = int(np.sum(fs_mask))

        rows.append(
            {
                "model_run_id": model_run_id,
                "sample_token": tok,
                "n_pred": n_pred,
                "n_rare_pred": n_rare,
                "n_uncertain_pred": n_unc,
                "max_uncertainty": max_unc,
                "n_unmatched_clusters": n_unmatched,
                "n_far_sparse_pred": n_fs,
                "near_noise_ratio": near_noise,
                "local_hour": int(fm.local_hour),
            }
        )
    return pd.DataFrame(rows)


def score_signals(
    frame_signals: pd.DataFrame,
    miner_cfg: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
    beta: Optional[float] = None,
    ref_signals: Optional[pd.DataFrame] = None,
    miner_run_id: str = "miner_lf_v1",
) -> pd.DataFrame:
    """Compute normalized intensities s_r1..s_r4 and combined rarity_score (strictly label-free)."""
    w = weights if weights is not None else miner_cfg["weights"]
    b_val = float(beta if beta is not None else miner_cfg.get("multi_tag_bonus_beta", 0.3))
    night_hours = set(int(h) for h in miner_cfg.get("night_local_hours", [19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5]))

    ref = ref_signals if ref_signals is not None and len(ref_signals) > 0 else frame_signals
    sorted_pred = np.sort(ref["n_pred"].to_numpy(dtype=np.float64))
    sorted_fs = np.sort(ref["n_far_sparse_pred"].to_numpy(dtype=np.float64))
    p95_pred = float(np.percentile(sorted_pred, 95)) if len(sorted_pred) else 1.0
    p95_unmatched = max(1.0, float(np.percentile(ref["n_unmatched_clusters"].to_numpy(dtype=np.float64), 95)))
    p90_noise = float(np.percentile(ref["near_noise_ratio"].to_numpy(dtype=np.float64), 90)) if len(ref) else 1.0
    p95_fs = max(1.0, float(np.percentile(sorted_fs, 95))) if len(sorted_fs) else 1.0

    rows: List[Dict[str, Any]] = []
    for r in frame_signals.itertuples(index=False):
        # R1': Max-focused combination of box uncertainty, unmatched clusters, and rare-in-10 detections
        u_clust = min(1.0, float(r.n_unmatched_clusters) / p95_unmatched)
        u_rare = min(1.0, float(r.n_rare_pred) / 2.0)
        s_r1 = float(min(1.0, max(float(r.max_uncertainty), 0.7 * u_clust, 0.8 * u_rare)))

        # R2': Far-sparse predicted boxes normalized by P95
        s_r2 = float(min(1.0, float(r.n_far_sparse_pred) / p95_fs)) if r.n_far_sparse_pred > 0 else 0.0

        # R3': Crowdedness percentile of confident predicted boxes
        pct_pred = float(np.searchsorted(sorted_pred, r.n_pred, side="right") / max(1, len(sorted_pred)))
        s_r3 = pct_pred if r.n_pred >= p95_pred and r.n_pred > 0 else (0.4 * pct_pred if pct_pred >= 0.85 else 0.0)

        # R4': Rain backscatter noise (>= P90) + Night local hour
        is_rain = r.near_noise_ratio >= p90_noise and r.near_noise_ratio > 0.0
        is_night = int(r.local_hour) in night_hours
        s_r4 = 1.0 if (is_rain and is_night) else (0.75 if (is_rain or is_night) else 0.0)

        n_active = sum(1 for v in (s_r1, s_r2, s_r3, s_r4) if v >= 0.5)
        score = (
            float(w["R1"]) * s_r1
            + float(w["R2"]) * s_r2
            + float(w["R3"]) * s_r3
            + float(w["R4"]) * s_r4
            + b_val * max(0, n_active - 1)
        )
        rows.append(
            {
                "miner_run_id": miner_run_id,
                "sample_token": r.sample_token,
                "s_r1": round(s_r1, 5),
                "s_r2": round(s_r2, 5),
                "s_r3": round(s_r3, 5),
                "s_r4": round(s_r4, 5),
                "n_active": n_active,
                "rarity_score": round(score, 5),
            }
        )
    return pd.DataFrame(rows)


def rank_with_diversity(
    scored_df: pd.DataFrame,
    frame_meta: pd.DataFrame,
    scene_penalty: float = 0.85,
    min_time_gap_sec: float = 3.0,
    top_k: Optional[int] = None,
) -> pd.DataFrame:
    """Rank frames descending by rarity_score with scene diversity penalty AND min time gap (Day 19).

    Two selected frames from the same scene must be separated by at least `min_time_gap_sec`
    in the primary diverse pass; any deferred frames are appended by raw score afterward so
    every frame receives a valid rank while Top-K / Top-M strictly respects diversity.
    """
    merged = scored_df.merge(
        frame_meta[["sample_token", "scene_token", "timestamp"]], on="sample_token", how="left"
    )
    merged = merged.sort_values(["rarity_score", "sample_token"], ascending=[False, True]).reset_index(drop=True)

    gap_us = int(round(min_time_gap_sec * 1e6))
    n = len(merged)
    target = n if top_k is None else min(n, int(top_k))

    # Fast greedy selection using per-scene penalty tracking
    scores = merged["rarity_score"].to_numpy(dtype=np.float64)
    scenes = merged["scene_token"].tolist()
    timestamps = merged["timestamp"].to_numpy(dtype=np.int64)

    selected_indices: List[int] = []
    used = np.zeros(n, dtype=bool)
    deferred = np.zeros(n, dtype=bool)
    scene_count: Dict[str, int] = {}
    scene_times: Dict[str, List[int]] = {}

    # Maintain current effective score = raw_score * (scene_penalty ** scene_count[scene])
    eff_scores = scores.copy()
    scene_to_rows: Dict[str, List[int]] = {}
    for i, sc in enumerate(scenes):
        scene_to_rows.setdefault(sc, []).append(i)

    while len(selected_indices) < target:
        avail = (~used) & (~deferred)
        if not np.any(avail):
            break
        # Pick highest effective score among available rows
        masked = np.where(avail, eff_scores, -1e18)
        best_i = int(np.argmax(masked))
        sc = scenes[best_i]
        ts = int(timestamps[best_i])

        # Check time gap against already-selected frames in the same scene
        prev_ts = scene_times.get(sc, [])
        if any(abs(ts - t0) < gap_us for t0 in prev_ts):
            deferred[best_i] = True
            continue

        used[best_i] = True
        selected_indices.append(best_i)
        scene_times.setdefault(sc, []).append(ts)
        c_new = scene_count.get(sc, 0) + 1
        scene_count[sc] = c_new
        # Update effective score for remaining frames in this scene
        factor = scene_penalty ** c_new
        for j in scene_to_rows[sc]:
            if not used[j]:
                eff_scores[j] = scores[j] * factor

    # Append remaining / deferred frames in raw score order if full ranking requested
    if top_k is None and len(selected_indices) < n:
        rem = [i for i in range(n) if not used[i]]
        selected_indices.extend(rem)

    out = merged.iloc[selected_indices].copy().reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=np.int32)
    return out.drop(columns=["scene_token", "timestamp"])
