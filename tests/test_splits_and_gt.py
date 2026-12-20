"""Kiểm thử G1: chia `scene` chống rò dữ liệu, chống vòng lặp, luật GT R1–R4, ghép CODA và múi giờ."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from src.data.build_gt_and_splits import (
    assign_scene_splits,
    build_gt_tables,
    compute_local_hour,
    match_coda_annotations,
)


def _make_fake_scenes(n_train: int = 700, n_val: int = 150, frames_per_scene: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n_train):
        rows.append(
            {"scene_token": f"tr_{i:04d}", "scene_name": f"scene-{i:04d}", "official_split": "train", "nbr_samples": frames_per_scene}
        )
    for j in range(n_val):
        rows.append(
            {"scene_token": f"va_{j:04d}", "scene_name": f"scene-{1000+j:04d}", "official_split": "val", "nbr_samples": frames_per_scene}
        )
    return pd.DataFrame(rows)


def test_zero_scene_overlap_and_reproducible():
    """Xác nhận chia `scene` ở quy mô trainval (700+150) có 0 trùng lặp giữa 4 vai trò và tái lập theo seed."""
    sc = _make_fake_scenes(700, 150, 40)
    s1 = assign_scene_splits(sc, seed=42, n0_target_frames=4000, calib_scene_ratio=0.10)
    s2 = assign_scene_splits(sc, seed=42, n0_target_frames=4000, calib_scene_ratio=0.10)
    assert s1["role"].tolist() == s2["role"].tolist(), "Same seed must produce identical scene splits"

    # Zero overlap across roles
    roles = ["n0", "calib", "pool", "val"]
    sets = {r: set(s1.loc[s1["role"] == r, "scene_token"]) for r in roles}
    for r in roles:
        assert len(sets[r]) > 0, f"Role {r} should be non-empty"
    for i, r1 in enumerate(roles):
        for r2 in roles[i + 1 :]:
            assert sets[r1].isdisjoint(sets[r2]), f"Scene leakage between {r1} and {r2}!"

    # Official val scenes must stay strictly in val
    assert sets["val"] == set(sc.loc[sc["official_split"] == "val", "scene_token"])
    n0_frames = int(s1.loc[s1["role"] == "n0", "nbr_samples"].sum())
    assert 4000 <= n0_frames <= 4040, f"Unexpected n0_frames={n0_frames}"


def test_mini_scale_splits_non_empty():
    """Xác nhận chia `scene` ở quy mô `v1.0-mini` (8+2) đảm bảo đủ cả 4 vai trò không rỗng."""
    sc = _make_fake_scenes(8, 2, 40)
    s = assign_scene_splits(sc, seed=42, n0_target_frames=4000, calib_scene_ratio=0.10)
    for role in ["n0", "calib", "pool", "val"]:
        assert (s["role"] == role).sum() >= 1, f"Mini split missing role {role}"


def test_gt_rules_and_no_val_leakage():
    """Xác nhận luật R1–R4, loại box 0 điểm, regex nguyên từ (`train`≠`rain`) và `val` không rò vào `P95`."""
    # 20 train frames + 1 val frame with extreme object count (200) to verify val doesn't shift P95
    frame_rows = []
    split_rows = []
    desc_map = {"sc_tr": "Wait for train, Rainy road", "sc_tr_dry": "Wait for train crossing", "sc_va": "Night scene"}
    for i in range(20):
        sc = "sc_tr_dry" if i == 0 else "sc_tr"
        frame_rows.append(
            {
                "sample_token": f"f_{i}",
                "scene_token": sc,
                "scene_name": "scene-0001",
                "location": "boston-seaport",
                "timestamp": 1532402927000000 + i * 500000,
                "local_hour": 14,
                "lidar_path": f"samples/LIDAR_TOP/f_{i}.pcd.bin",
                "cam_front_path": f"samples/CAM_FRONT/n008-cam_{i}.jpg",
            }
        )
        split_rows.append(
            {"sample_token": f"f_{i}", "scene_token": sc, "scene_name": "scene-0001", "official_split": "train", "role": "pool"}
        )
    frame_rows.append(
        {
            "sample_token": "f_val",
            "scene_token": "sc_va",
            "scene_name": "scene-9999",
            "location": "singapore-onenorth",
            "timestamp": 1532402927000000,
            "local_hour": 22,
            "lidar_path": "samples/LIDAR_TOP/f_val.pcd.bin",
            "cam_front_path": "samples/CAM_FRONT/n008-cam_val.jpg",
        }
    )
    split_rows.append(
        {"sample_token": "f_val", "scene_token": "sc_va", "scene_name": "scene-9999", "official_split": "val", "role": "val"}
    )

    frame_meta = pd.DataFrame(frame_rows)
    # Anti-circularity: FRAME_META must not carry scene description or label columns
    forbidden = {"description", "scene_description", "gt_tag", "is_rare_class"}
    assert forbidden.isdisjoint(set(frame_meta.columns))

    split_assign = pd.DataFrame(split_rows)

    objs = []
    aid = 0
    # f_0..f_18 have 2 cars + 1 occluded 0-pt far car (must NOT trigger R2!)
    for i in range(19):
        sc = "sc_tr_dry" if i == 0 else "sc_tr"
        for _ in range(2):
            objs.append({"ann_token": f"a{aid}", "sample_token": f"f_{i}", "scene_token": sc, "category_name": "vehicle.car", "distance_m": 15.0, "num_lidar_pts": 50, "visibility_level": "v80-100"})
            aid += 1
        objs.append({"ann_token": f"a{aid}", "sample_token": f"f_{i}", "scene_token": sc, "category_name": "vehicle.car", "distance_m": 50.0, "num_lidar_pts": 0, "visibility_level": "v0-40"})
        aid += 1
    # f_19 has 20 cars (crowded >= P95), 1 animal (R1), 3 visible far sparse cars (R2 >= P95)
    for _ in range(20):
        objs.append({"ann_token": f"a{aid}", "sample_token": "f_19", "scene_token": "sc_tr", "category_name": "vehicle.car", "distance_m": 15.0, "num_lidar_pts": 50, "visibility_level": "v80-100"})
        aid += 1
    objs.append({"ann_token": f"a{aid}", "sample_token": "f_19", "scene_token": "sc_tr", "category_name": "animal", "distance_m": 12.0, "num_lidar_pts": 20, "visibility_level": "v80-100"})
    aid += 1
    for _ in range(3):
        objs.append({"ann_token": f"a{aid}", "sample_token": "f_19", "scene_token": "sc_tr", "category_name": "vehicle.car", "distance_m": 45.0, "num_lidar_pts": 3, "visibility_level": "v0-40"})
        aid += 1
    # Val frame has 200 cars — must NOT inflate train P95!
    for _ in range(200):
        objs.append({"ann_token": f"a{aid}", "sample_token": "f_val", "scene_token": "sc_va", "category_name": "vehicle.car", "distance_m": 10.0, "num_lidar_pts": 40, "visibility_level": "v80-100"})
        aid += 1

    gt_cfg = {
        "r1_freq_threshold": 0.0025,
        "r1_lt3d_few_classes": ["animal"],
        "r2_min_distance_m": 40.0,
        "r2_min_lidar_pts": 1,
        "r2_max_lidar_pts": 5,
        "r2_frame_count_percentile": 95,
        "r3_object_count_percentile": 95,
        "r4_keywords": ["rain", "night"],
    }
    class_stat, object_gt, gt_tag, summary = build_gt_tables(frame_meta, split_assign, desc_map, pd.DataFrame(objs), gt_cfg)

    f19_tags = set(gt_tag.loc[gt_tag["sample_token"] == "f_19", "tag_code"])
    assert f19_tags == {"R1_RARE_CLASS", "R2_FAR_SPARSE", "R3_CROWDED", "R4_WEATHER_NIGHT"}, f"Got {f19_tags}"
    f0_tags = set(gt_tag.loc[gt_tag["sample_token"] == "f_0", "tag_code"])
    assert "R4_WEATHER_NIGHT" not in f0_tags, "'train' must NOT false-match 'rain'!"
    assert "R2_FAR_SPARSE" not in f0_tags, "0-pt occluded box must NOT trigger R2!"
    assert summary["p95_crowd_threshold_train"] < 25.0, "Val frame leaked into train P95!"
    assert "R4_WEATHER_NIGHT" in set(gt_tag.loc[gt_tag["sample_token"] == "f_val", "tag_code"])


def test_coda_matching_and_local_hour():
    """Xác nhận ghép tệp JSON CODA về `sample_token` và quy đổi múi giờ Boston/Singapore chính xác."""
    fm = pd.DataFrame(
        [
            {"sample_token": "tok_a", "cam_front_path": "samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404.jpg"},
            {"sample_token": "tok_b", "cam_front_path": "samples/CAM_FRONT/other.jpg"},
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        coda_dir = Path(tmp)
        coda_json = {
            "images": [
                {"id": 7, "file_name": "nuscenes/n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404.jpg"},
                {"id": 8, "file_name": "kitti/000001.png"},
            ],
            "categories": [{"id": 1, "name": "debris"}, {"id": 2, "name": "dog"}],
            "annotations": [{"id": 1, "image_id": 7, "category_id": 1}, {"id": 2, "image_id": 7, "category_id": 2}],
        }
        (coda_dir / "coda_base.json").write_text(json.dumps(coda_json), encoding="utf-8")
        matched = match_coda_annotations(fm, coda_dir)
        assert len(matched) == 1
        assert matched.iloc[0]["sample_token"] == "tok_a"
        assert matched.iloc[0]["n_corner_objects"] == 2
        assert matched.iloc[0]["corner_categories"] == "debris|dog"

    # 2018-08-01 19:00:00 UTC -> Boston (UTC-4 EDT) = 15h, Singapore (UTC+8) = 3h
    ts_us = 1533150000_000000
    assert compute_local_hour(ts_us, "boston-seaport") == 15
    assert compute_local_hour(ts_us, "singapore-onenorth") == 3


if __name__ == "__main__":
    test_zero_scene_overlap_and_reproducible()
    test_mini_scale_splits_non_empty()
    test_gt_rules_and_no_val_leakage()
    test_coda_matching_and_local_hour()
    print("ALL G1 SPLIT & GT TESTS PASSED!")
