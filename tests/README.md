# Kiểm thử (`tests/`)

Thư mục chứa toàn bộ bộ kiểm thử tự động cho dự án **N3-07C v2**:

| Tệp | Phạm vi kiểm thử |
|---|---|
| `test_config_and_auto_qc.py` | Hợp lệ của `src/config.yaml`, tái lập `TRAIN_SUBSET`, augmentation LiDAR và **Auto QC 3D** (cao độ `z`, co kích thước qua chuỗi frame, `IoU ≥ 0.7` kiểm chéo 2D–3D) |
| `test_splits_and_gt.py` | Chống rò dữ liệu (`0` trùng `scene` giữa `n0`, `calib`, `pool`, `val`), tái lập `SPLIT_ASSIGN`, chống rò `val` vào `P95`, luật GT R1–R4, ghép CODA & múi giờ |
| `test_mining_and_eval_a.py` | **Chống vòng lặp (kiểm tra AST)** cho `label_free_miner.py` & `infer_pp.py`, thống kê point cloud, đa dạng `Δt ≥ 3 s` + phạt `scene`, công thức Precision@K / Recall@K / Rare-hour, kích thước bằng nhau các nhánh G4 |
| `test_eval_layer_b.py` | AP khoảng cách tâm BEV theo lát cắt (`dist_40_plus`, `rain`…) và tổng hợp 3 seed + kiểm định **BR-06 (`Δ > std`)** |
| `test_export_web_data.py` | Xuất tệp `frames.json` thật cho `web/demo.html` |
| `test_pointpillars.py` | Forward, loss/backward, decode + circle NMS, point cloud rỗng, đếm điểm BEV, lưu & resume checkpoint `PointPillarsCenterNet` |
| `run_all.py` | Chạy toàn bộ bộ kiểm thử bằng một lệnh |
| `TEST_PLAN.md` | Bảng 18 Test Case (`TC-01`–`TC-18`) ánh xạ trực tiếp tới `FR`/`BR` trong BRD |

## Cách chạy

```bash
# Chạy toàn bộ 6 bộ test (bao gồm train/resume PointPillars CPU)
python tests/run_all.py

# Chạy nhanh 5 bộ test logic/QC (bỏ qua train CPU)
python tests/run_all.py --fast
```
