# Kế hoạch & Bảng Test Case — N3-07C (v2)

Ánh xạ trực tiếp các bài kiểm thử tự động trong `tests/` với yêu cầu chức năng (`FR`) và quy tắc nghiệp vụ (`BR`) của [02-brd.md](../T%C3%A0i%20li%E1%BB%87u%20ph%C3%A2n%20t%C3%ADch%20v%C3%A0%20thi%E1%BA%BFt%20k%E1%BA%BF/02-brd.md).

| Mã TC | Mô tả kiểm thử | Ánh xạ BRD | Tệp / Hàm kiểm thử | Trạng thái |
|---|---|---|---|---|
| TC-01 | Tính hợp lệ của `src/config.yaml` (chia theo scene, R2 `pts≥1`, `Δt≥3s`, 3 seed, 5⊂10 lớp) | FR-19, BR-03 | `test_config_and_auto_qc.py::test_config_yaml_validity` | Pass |
| TC-02 | Tái lập danh sách `TRAIN_SUBSET` khi chạy lại với cùng seed | NFR-03, BO-5 | `test_config_and_auto_qc.py::test_train_subset_reproducibility` | Pass |
| TC-03 | Tăng cường dữ liệu LiDAR giữ đúng hình dạng mảng, không sinh `NaN`/`Inf` | FR-14 | `test_config_and_auto_qc.py::test_lidar_augmentation_preserves_shape_and_finite` | Pass |
| TC-04 | Auto QC 3D: bất thường cao độ đáy `z`, co kích thước track, `IoU ≥ 0.7` kiểm chéo 2D–3D | Day 14/25/26/27 | `test_config_and_auto_qc.py::test_auto_qc_3d_rules` | Pass |
| TC-05 | Chống rò dữ liệu: 0 trùng `scene` giữa `n0`, `calib`, `pool`, `val` ở quy mô trainval (700+150) & tái lập | NFR-05, FR-01 | `test_splits_and_gt.py::test_zero_scene_overlap_and_reproducible` | Pass |
| TC-06 | Chia `scene` trên quy mô `v1.0-mini` đảm bảo đủ 4 vai trò không rỗng | FR-01 | `test_splits_and_gt.py::test_mini_scale_splits_non_empty` | Pass |
| TC-07 | Luật GT R1–R4, loại box `0` điểm, regex nguyên từ (`train`≠`rain`) và `val` không rò vào `P95` | FR-03, BR-03, NFR-05 | `test_splits_and_gt.py::test_gt_rules_and_no_val_leakage` | Pass |
| TC-08 | Ghép chú thích CODA về `sample_token` & quy đổi giờ địa phương Boston/Singapore | FR-04, FR-06 | `test_splits_and_gt.py::test_coda_matching_and_local_hour` | Pass |
| TC-09 | **Chống vòng lặp (AST):** `label_free_miner.py` & `infer_pp.py` không tham chiếu bảng nhãn/GT | BR-04 | `test_mining_and_eval_a.py::test_anti_circularity_no_gt_references` | Pass |
| TC-10 | Trích thống kê point cloud không nhìn nhãn (nhiễu gần mưa & cụm điểm lạ ngoài box) | FR-06 | `test_mining_and_eval_a.py::test_pc_frame_stats_rain_and_unmatched_cluster` | Pass |
| TC-11 | Xếp hạng đa dạng: phạt trùng `scene` (`0.85^k`) và giãn thời gian `Δt ≥ 3 s` | FR-07 | `test_mining_and_eval_a.py::test_rank_with_diversity_time_gap_and_scene_penalty` | Pass |
| TC-12 | Công thức Precision@K, Recall@K (nuScenes & CODA), Rare/hour & kích thước bằng nhau cho A+, B, C | FR-10, FR-11, BR-05 | `test_mining_and_eval_a.py::test_layer_a_metrics_and_g4_subsets` | Pass |
| TC-13 | Chuỗi `build_frame_signals` → `score_signals` → hiệu chỉnh trọng số trên `calib` | FR-06, FR-07 | `test_mining_and_eval_a.py::test_signal_pipeline_and_calibration` | Pass |
| TC-14 | Tính AP khoảng cách tâm BEV theo lát cắt (`dist_40_plus`, `rain`…) khớp chuẩn nuScenes | FR-15 | `test_eval_layer_b.py::test_sliced_bev_ap_exact_and_shifted` | Pass |
| TC-15 | Tổng hợp 3 seed (`mean ± std`), `Δ vs A+` và kiểm định quy tắc **BR-06 (`Δ > std`)** | BO-4, BR-06 | `test_eval_layer_b.py::test_aggregate_3seed_br06_significance` | Pass |
| TC-16 | Xuất `frames.json` thật (frames, GT, CODA, preds, metrics) cho `web/demo.html` | FR-18 | `test_export_web_data.py::test_export_web_frames_json` | Pass |
| TC-17 | Forward, loss/backward, decode circle NMS, point cloud rỗng và đếm điểm BEV cho `PointPillarsCenterNet` | FR-05, FR-14 | `test_pointpillars.py::test_forward_loss_decode` (+2 hàm) | Pass |
| TC-18 | Lưu checkpoint mỗi epoch và resume mượt từ epoch 1 → epoch 2 | FR-16, NFR-02 | `test_pointpillars.py::test_train_save_and_resume` | Pass |

## Lệnh xác minh

```bash
python tests/run_all.py          # Chạy toàn bộ 18 test case (6 bộ test)
python tests/run_all.py --fast   # Chạy nhanh TC-01..TC-16 (bỏ qua train CPU)
```
