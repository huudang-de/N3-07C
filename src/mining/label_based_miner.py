"""Miner theo nhãn (đọc `GT_TAG`), tách riêng để chọn tập huấn luyện cho Nhánh B ở G4."""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from src.mining.label_free_miner import rank_with_diversity

TAG_TO_KEY = {
    "R1_RARE_CLASS": "R1",
    "R2_FAR_SPARSE": "R2",
    "R3_CROWDED": "R3",
    "R4_WEATHER_NIGHT": "R4",
}


def score_and_rank_from_gt(
    frame_meta: pd.DataFrame,
    gt_tag: pd.DataFrame,
    weights: Dict[str, float],
    beta: float = 0.3,
    scene_penalty: float = 0.85,
    min_time_gap_sec: float = 3.0,
    miner_run_id: str = "miner_label_based_v1",
    top_k: Optional[int] = None,
) -> pd.DataFrame:
    """Chấm điểm trực tiếp từ `GT_TAG` và xếp hạng đa dạng giống hệt Nhánh C để chọn dữ liệu Nhánh B.

    Args:
        frame_meta: Bảng `FRAME_META` của tập `pool`.
        gt_tag: Bảng `GT_TAG` chứa các tag R1–R4 và `strength`.
        weights: Bộ trọng số `{R1, R2, R3, R4}`.
        beta: Hệ số thưởng khi frame mang nhiều tag cùng lúc.
        scene_penalty: Hệ số phạt trùng `scene`.
        min_time_gap_sec: Khoảng giãn thời gian tối thiểu (giây) giữa 2 frame cùng `scene`.
        miner_run_id: Mã định danh lượt chạy miner theo nhãn.
        top_k: Nếu đặt, chỉ lấy Top-K frame đầu.

    Returns:
        Bảng điểm và thứ hạng `rank` của các frame theo nhãn GT.
    """
    tag_map: Dict[str, Dict[str, float]] = {}
    if len(gt_tag) > 0:
        for r in gt_tag.itertuples(index=False):
            k = TAG_TO_KEY.get(r.tag_code)
            if k:
                tag_map.setdefault(r.sample_token, {})[k] = float(r.strength)

    rows: List[Dict[str, object]] = []
    for fm in frame_meta.itertuples(index=False):
        t = tag_map.get(fm.sample_token, {})
        s1, s2, s3, s4 = t.get("R1", 0.0), t.get("R2", 0.0), t.get("R3", 0.0), t.get("R4", 0.0)
        n_tags = len(t)
        sc = (
            float(weights["R1"]) * s1
            + float(weights["R2"]) * s2
            + float(weights["R3"]) * s3
            + float(weights["R4"]) * s4
            + float(beta) * max(0, n_tags - 1)
        )
        rows.append(
            {
                "miner_run_id": miner_run_id,
                "sample_token": fm.sample_token,
                "s_r1": round(s1, 5),
                "s_r2": round(s2, 5),
                "s_r3": round(s3, 5),
                "s_r4": round(s4, 5),
                "n_active": n_tags,
                "rarity_score": round(sc, 5),
            }
        )

    scored = pd.DataFrame(rows)
    return rank_with_diversity(
        scored,
        frame_meta,
        scene_penalty=scene_penalty,
        min_time_gap_sec=min_time_gap_sec,
        top_k=top_k,
    )
