# Checklist triển khai dự án — N3-07C (v2)

> **RareFrame Miner** · Dự án cá nhân · Google Colab + Drive · Đánh giá 2 lớp (Ground truth + Thực nghiệm huấn luyện)

---

## Hoàn thành trước đó (Phân tích & thiết kế)
- [x] Viết bộ tài liệu v2 (`01` Tổng quan, `02` BRD, `03` Mô hình dự án, `04` Mô hình dữ liệu, `05` Phác thảo web)
- [x] Tạo Landing page (`web/index.html`) và Web demo 4 tab (`web/demo.html`)
- [x] Khởi tạo repo GitHub (`huudang-de/N3-07C`), `README.md`, thư mục `src/`, `tests/`
- [x] Bật GitHub Pages cho landing page & web demo

---

## G0. Chuẩn bị môi trường (Colab + Drive)
- [x] Đăng ký tài khoản nuScenes & chuẩn bị thư mục Google Drive (`13uBwW4o_WVdtQYneYCu6ubAEuJlin5Iv`)
- [x] Tạo `src/config.yaml` (ngưỡng R1–R4, trọng số `w`, `β`, `Δt = 3 s`, `N0 = 4000`, `M = 2000`, 3 seed)
- [x] Tạo Notebook G0 (`src/training/G0_colab_setup.ipynb`): mount Drive, cài `nuscenes-devkit` (`--no-deps`), chạy Pure-PyTorch `PointPillarsCenterNet` (thay OpenPCDet do Colab chạy Python 3.13 + CUDA 13.0)
- [x] Tải `v1.0-mini` lên Drive (`10 scenes | 404 keyframes | 404 LIDAR_TOP | 392.5 MB`)
- [x] Chạy Notebook G0 trên Colab GPU: train thử **1 epoch PointPillars (1 sweep)** + lưu/load lại checkpoint từ Drive (`Epoch 1: loss 4.40, 41.8s` → `Resume Epoch 2: loss 3.30, 29.1s`)
- **Gate G0 (ĐẠT):** Train + resume + decode (`score ≥ 0.10`) chạy mượt trên Colab T4 (~4.8 phút/epoch cho `N0 = 4.000` frame).

---

## G1. Dữ liệu, phân chia `scene` & Ground truth
- [x] Viết script tải từng blob `v1.0-trainval` (`src/data/G0_download_data.ipynb`, chỉ rút `samples/LIDAR_TOP` + metadata)
- [x] Viết pipeline G1 (`src/data/build_gt_and_splits.py` + `src/data/G1_build_gt_and_splits.ipynb`): `FRAME_META`, `SPLIT_ASSIGN` theo `scene`, `OBJECT_GT`, `CLASS_STAT`, `GT_TAG` R1–R4, `CODA_MATCH`
- [x] Viết test trong `tests/test_splits_and_gt.py` kiểm tra **0 trùng `scene`**, tái lập theo seed, chống vòng lặp và chống rò `val` (đã pass cục bộ)
- [x] Chạy Notebook G1 trên `v1.0-mini` để kiểm tra trọn vòng
- [x] Tải `v1.0-trainval_meta.tgz` & chú thích CODA (`corner_case.json`, `nuscenes_indices.json`) lên Drive
- [x] Chạy Notebook G1 trên `v1.0-trainval` (34.149 frame, 0 trùng scene, 134/134 CODA khớp), hiệu chỉnh & chốt ngưỡng R1 (`18.32%`), R2 (`6.11%`), R3 (`4.89%`), R4 (`29.33%`)
- [x] Tải xong 10 phần LiDAR blobs (`samples/LIDAR_TOP` của `v1.0-trainval`, Part 01–10) lên Drive
- **Gate G1 (ĐẠT 100%):** Đủ 10/10 phần LiDAR `v1.0-trainval`, 100% keyframe có `GT_TAG` đã hiệu chỉnh, 134/134 CODA khớp, 0 trùng `scene`.

---

## G2. Huấn luyện mô hình base A & suy luận trên `pool`
- [x] Viết script suy luận không nhìn nhãn (`src/training/infer_pp.py`): xuất `PREDICTION` sau NMS (`score ≥ 0.10`) + `pts_in_box` + `pc_stats.parquet`
- [x] Tạo Notebook G2+G3 (`src/mining/G2_G3_trainA_mine_evalA.ipynb`) hỗ trợ tự động resume từ Drive
- [x] Train nhánh **A** (`N0 = 4.008` frame, `seed 42`, 20 epoch: `loss 1.8083`, `~4.3 phút/epoch`) trên `v1.0-trainval`
- [ ] Train thêm nhánh **A** cho `seed 102`, `seed 202` (chạy tự động trong Notebook G4)
- [ ] Đánh giá nhánh **A** trên tập `val` chính thức → bảng `EVAL_RESULT` (chạy tự động trong Notebook G4)
- [x] Chạy suy luận mô hình A (`seed 42`) trên `calib` + `pool` (`24.122` frame) → lưu `predictions.parquet` & `pc_stats.parquet`
- **Gate G2 (ĐẠT seed 42; seed 102 & 202 chạy tiếp trong G4).**

---

## G3. Miner không nhìn nhãn & Đánh giá Lớp A
- [x] Viết miner không nhìn nhãn (`src/mining/label_free_miner.py`), miner theo nhãn cho nhánh B (`src/mining/label_based_miner.py`), và bộ đánh giá Lớp A (`src/eval/eval_layer_a.py`)
- [x] Viết test trong `tests/test_mining_and_eval_a.py`: kiểm tra **chống vòng lặp (AST)**, giãn thời gian `Δt ≥ 3 s`, công thức Precision@K / Recall@K / Rare/hour, và kích thước bằng nhau của các nhánh G4 (đã pass cục bộ)
- [x] Chạy Notebook G2+G3 trên `v1.0-trainval` (`seed 42`):
  - **GT nuScenes `ANY`:** `P@50 = 0.740 vs 0.520`, `P@100 = 0.700 vs 0.550` (đạt mục tiêu `≥ 0.60`), `P@500 = 0.634 vs 0.462`
  - **CODA (87 cảnh trong `pool`):** `Recall@500 = 6/87 (6.90%)` vs random `1/87 (1.15%)` (**gấp 6.0×**)
  - **R1–R4 tại K=100:** Miner vượt random ở **4/4 loại** (`R1: 24 vs 22`, `R2: 7 vs 5`, `R3: 13 vs 6`, `R4: 43 vs 34`)
  - Đã xuất `train_subset_{A,A_plus,B,C}.json` và `reports/v1.0-trainval/frames.json` (`300` frame, `6.88 MB`)
- [ ] Tự duyệt nhanh 30–50 mẫu Top-K (Tab 2 demo bằng `frames.json` thật) để đo `t_review` thật (`HUMAN_AUDIT`) và kiểm tra lỗi trực quan
- **Gate G3 (ĐẠT phần Precision@K, Recall@K & CODA; ghi nhận phân tích `Rare/hour` giờ người vs giờ máy).**

---

## G4. Thực nghiệm huấn luyện — Lớp B
- [x] Viết bộ đánh giá Lớp B (`src/eval/eval_layer_b.py`): chấm chính thức `DetectionEval` (`mAP`/`NDS`/10 lớp/5 lớp ít), AP theo lát cắt (`dist_0_20`, `dist_20_40`, `dist_40_plus`, `rain`, `night`, `crowded`), tổng hợp 3 seed & kiểm định BR-06 (`Δ > std`)
- [x] Viết unit test Lớp B (`tests/test_eval_layer_b.py`, đã pass cục bộ)
- [x] Tạo Notebook G4 (`src/training/G4_layerB_experiments.ipynb`): tự động kiểm tra công bằng (cùng kích thước, 0 rò `val`), auto-skip nhánh xong / auto-resume checkpoint, xuất `eval_summary.json`
- [ ] Chạy thử trọn vòng Notebook G4 trên `v1.0-mini`
- [ ] Chạy thực nghiệm chính thức trên `v1.0-trainval` (3 seed mỗi nhánh `A`, `A+`, `B`, `C` — cùng `6.008` frame cho `A+`, `B`, `C`)
- [ ] *(Tuỳ chọn)* Chạy thêm biến thể trộn (`1.000 ca hiếm + 1.000 ngẫu nhiên`) nếu chọn 100% ca hiếm làm giảm AP lớp phổ biến (`car`, `pedestrian`)
- [ ] Phân tích **4 nguồn lỗi** (GT, cảm biến, ngưỡng/NMS, mô hình) và chốt kết luận theo BR-06 (`Δ > std`)
- **Gate G4:** Có đủ bảng kết quả 3 seed cho A, A+, B, C và kết luận rõ ràng (kể cả khi Δ không vượt std).

---

## G5. Nối web demo & Bàn giao
- [x] Viết script xuất `frames.json` thật từ kết quả Colab (`src/eval/export_web_data.py` + `tests/test_export_web_data.py`)
- [x] Nâng cấp `web/demo.html` tự động nạp `./data/frames.json` & `./data/eval_summary.json` (và nút chọn tệp JSON trực tiếp từ máy)
- [x] Chuẩn hoá 100% docstring tiếng Việt chuẩn Google-style (`Args`/`Returns`) cho toàn bộ `src/`
- [x] Cập nhật `README.md` với hướng dẫn chạy lại từng notebook theo thứ tự G0 → G5
- [ ] Sau khi chạy xong G4 trên `v1.0-trainval`: xuất `frames.json` & `eval_summary.json` thật đặt vào `web/data/` và điền số thật vào `web/index.html`
- [ ] Rà soát toàn bộ tiêu chí nghiệm thu trong `02-brd.md` (mục 11) & kiểm tra lại link GitHub Pages
- **Gate G5:** Reproducible từ README, số liệu trên web khớp hoàn toàn báo cáo.
