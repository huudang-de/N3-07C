"""Kiểm thử Lớp B (G4): tính AP khoảng cách tâm BEV theo lát cắt và tổng hợp 3 seed theo BR-06."""
from __future__ import annotations

import pandas as pd

from src.eval.eval_layer_b import aggregate_3seed_results, compute_sliced_bev_ap


def test_sliced_bev_ap_exact_and_shifted():
    """Xác nhận BEV AP = 1.0 khi dự đoán khớp trong 0.5 m, lọc đúng lát cắt mưa/>40 m và giảm khi lệch >4 m."""
    gt = pd.DataFrame(
        [
            {"sample_token": "f1", "class_name": "car", "x": 10.0, "y": 0.0, "distance_m": 10.0},
            {"sample_token": "f1", "class_name": "bicycle", "x": 45.0, "y": 0.0, "distance_m": 45.0},
            {"sample_token": "f2", "class_name": "car", "x": 15.0, "y": 5.0, "distance_m": 15.8},
        ]
    )
    # Perfect match on f1 car & f1 bicycle (>40m), completely missed (>4m away) on f2 car
    preds = pd.DataFrame(
        [
            {"sample_token": "f1", "class_name": "car", "score": 0.9, "x": 10.1, "y": 0.0, "distance_m": 10.1},
            {"sample_token": "f1", "class_name": "bicycle", "score": 0.8, "x": 45.2, "y": 0.0, "distance_m": 45.2},
            {"sample_token": "f2", "class_name": "car", "score": 0.7, "x": 25.0, "y": 5.0, "distance_m": 25.5},
        ]
    )
    slices = {"all": {"f1", "f2"}, "rain": {"f1"}}
    res = compute_sliced_bev_ap(gt, preds, slices, classes=("car", "bicycle"), rare_classes=("bicycle",))

    # On rain (only f1): both car and bicycle match within 0.5m -> AP = 1.0
    rain_all = res[(res["slice"] == "rain") & (res["class_name"] == "ALL")].iloc[0]["ap"]
    assert rain_all == 1.0, f"Expected rain ALL AP=1.0, got {rain_all}"

    # On dist_40_plus: only f1 bicycle exists and matches within 0.5m -> AP = 1.0
    far_bike = res[(res["slice"] == "dist_40_plus") & (res["class_name"] == "bicycle")].iloc[0]["ap"]
    assert far_bike == 1.0, f"Expected dist_40_plus bicycle AP=1.0, got {far_bike}"

    # On all: f2 car missed -> car AP < 1.0
    all_car = res[(res["slice"] == "all") & (res["class_name"] == "car")].iloc[0]["ap"]
    assert 0.4 <= all_car < 0.7, f"Unexpected all car AP={all_car}"


def test_aggregate_3seed_br06_significance():
    """Xác nhận tổng hợp 3 seed tính đúng `mean ± std`, `delta` so với `A_plus` và cờ BR-06 (`Δ > std`)."""
    rows = []
    # A_plus baseline across 3 seeds: 0.27, 0.28, 0.29 (mean=0.28, std=0.01)
    for seed, ap, nds in [(42, 0.27, 0.37), (102, 0.28, 0.38), (202, 0.29, 0.39)]:
        rows.append({"model_run_id": f"ap_{seed}", "branch": "A_plus", "seed": seed, "slice": "official_val", "class_name": "ALL", "ap": ap, "map": ap, "nds": nds})
    # Branch B: clear gain 0.31, 0.32, 0.33 (mean=0.32, delta=+0.04 > std=0.01 -> significant=True)
    for seed, ap, nds in [(42, 0.31, 0.40), (102, 0.32, 0.41), (202, 0.33, 0.42)]:
        rows.append({"model_run_id": f"b_{seed}", "branch": "B", "seed": seed, "slice": "official_val", "class_name": "ALL", "ap": ap, "map": ap, "nds": nds})
    # Branch C: tiny gain inside noise 0.281, 0.284, 0.287 (mean=0.284, delta=+0.004 < std=0.01 -> significant=False)
    for seed, ap, nds in [(42, 0.281, 0.38), (102, 0.284, 0.38), (202, 0.287, 0.38)]:
        rows.append({"model_run_id": f"c_{seed}", "branch": "C", "seed": seed, "slice": "official_val", "class_name": "ALL", "ap": ap, "map": ap, "nds": nds})

    agg = aggregate_3seed_results(pd.DataFrame(rows), baseline_branch="A_plus")
    b_row = agg[agg["branch"] == "B"].iloc[0]
    c_row = agg[agg["branch"] == "C"].iloc[0]
    assert b_row["n_seeds"] == 3
    assert abs(b_row["delta_ap_vs_base"] - 0.04) < 1e-4
    assert bool(b_row["significant_ap_gain"]) is True
    assert bool(c_row["significant_ap_gain"]) is False


if __name__ == "__main__":
    test_sliced_bev_ap_exact_and_shifted()
    test_aggregate_3seed_br06_significance()
    print("ALL G4 LAYER-B EVAL TESTS PASSED!")
