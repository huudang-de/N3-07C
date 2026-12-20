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
- [ ] Tải xong 10 phần LiDAR blobs (`samples/LIDAR_TOP` của `v1.0-trainval`) lên Drive để chạy G2–G4
- **Gate G1 (ĐẠT phần GT/Splits/EDA; chờ 10 LiDAR blobs cho G2):** 100% keyframe có `GT_TAG`, test chống rò dữ liệu pass, thống kê R1–R4 đã hiệu chỉnh.

---

## G2. Huấn luyện mô hình base A & suy luận trên `pool`
- [ ] Tạo danh sách `TRAIN_SUBSET` cho nhánh **A** (`N0 = 4.000` frame từ `n0`)
- [ ] Train nhánh **A** (PointPillars, 1 sweep) với **3 seed**, checkpoint mỗi epoch lên Drive
- [ ] Lưu đầy đủ metadata vào `MODEL_RUN` (kiến trúc, dataset, 10 class, seed, cấu hình, giấy phép)
- [ ] Đánh giá nhánh **A** trên tập `val` chính thức → bảng `EVAL_RESULT` (mốc tham chiếu ban đầu)
- [ ] Chạy suy luận mô hình A trên `calib` và `pool`, lưu `PREDICTION` **sau NMS với `score ≥ 0.1`** + đếm `pts_in_box` từ point cloud
- **Gate G2:** Có đủ 3 checkpoint nhánh A, bảng `EVAL_RESULT` của A, và `PREDICTION` đầy đủ cho `calib` + `pool`.

---

## G3. Miner không nhìn nhãn & Đánh giá Lớp A
- [ ] Viết pipeline trích `FRAME_SIGNAL` từ `PREDICTION` + point cloud + `FRAME_META` (tuyệt đối không đọc nhãn hay `scene.description`)
- [ ] Viết test trong `tests/` kiểm tra **chống vòng lặp** (miner không truy cập bảng nhãn/GT) và Auto QC 3D (`z`, kích thước box)
- [ ] Tính cường độ `s_r1..s_r4` (`Max` cho R1′, đếm/tỉ lệ cho R2′, phân vị cho R3′, nhiễu gần + giờ địa phương cho R4′)
- [ ] Tinh chỉnh trọng số `w`, `β` trên tập `calib`, khoá cấu hình lại
- [ ] Chấm điểm `MINER_SCORE` trên `pool`, xếp hạng có phạt trùng `scene` (`× 0.85^k`) + **giãn thời gian `Δt ≥ 3 s`**
- [ ] Sinh `MINER_SCORE` cho miner theo nhãn (dùng cho nhánh B)
- [ ] Tự duyệt nhanh 30–50 mẫu Top-K (Tab 2 demo) để đo `t_review` thật (`HUMAN_AUDIT`) và kiểm tra lỗi trực quan
- [ ] Tính `MINING_METRIC` trên `pool`: Baseline (ngẫu nhiên) vs Pilot (Miner) tại `K = 50, 100, 500` — Precision@K, Recall@K (nuScenes GT & CODA), Rare/hour
- [ ] Viết test kiểm tra công thức tính chỉ số trong `tests/`
- **Gate G3:** Pilot vượt baseline ở Precision@K, Recall@K và Rare/hour; có kết quả đối chiếu CODA.

---

## G4. Thực nghiệm huấn luyện — Lớp B
- [ ] Tạo 3 tập `TRAIN_SUBSET` có **cùng đúng 6.000 frame** (`N0 = 4.000` + `M = 2.000` từ `pool`):
  - [ ] **A+:** `4.000 + 2.000` ngẫu nhiên (baseline công bằng)
  - [ ] **B:** `4.000 + Top-2.000` miner theo nhãn
  - [ ] **C:** `4.000 + Top-2.000` miner không nhìn nhãn
- [ ] Chạy test xác nhận 3 nhánh bằng đúng số frame và không chứa scene của `val`
- [ ] Train nhánh **A+** (3 seed, cùng cấu hình/augmentation) → đánh giá trên `val`
- [ ] Train nhánh **B** (3 seed) → đánh giá trên `val`
- [ ] Train nhánh **C** (3 seed) → đánh giá trên `val`
- [ ] *(Tuỳ chọn)* Chạy thêm biến thể trộn (vd `1.000 ca hiếm + 1.000 ngẫu nhiên`) nếu chọn 100% ca hiếm làm giảm AP lớp phổ biến (`car`, `pedestrian`)
- [ ] *(Tuỳ chọn)* Train nhánh **D** (toàn bộ `train`) làm mức trần tham chiếu
- [ ] Tổng hợp `EVAL_RESULT` (trung bình ± độ lệch chuẩn qua 3 seed) theo các lát cắt: tổng (`mAP`, `NDS`), 5 lớp ít, khoảng cách `> 40 m`, mưa/đêm
- [ ] Phân tích **4 nguồn lỗi** (GT, cảm biến, ngưỡng/NMS, mô hình) và kiểm tra điều kiện kết luận `Δ > std`
- **Gate G4:** Có đủ bảng kết quả 3 seed cho A, A+, B, C và kết luận rõ ràng (kể cả khi Δ không vượt std).

---

## G5. Nối web demo & Bàn giao
- [ ] Xuất `frames.json` (tập `pool` thật) và `eval_summary.json` (bảng tổng hợp Lớp B thật) từ Colab
- [ ] Nối dữ liệu thật vào `web/demo.html` và điền số thật vào bảng kết quả trong `web/index.html`
- [ ] Cập nhật `README.md` với hướng dẫn chạy lại từng notebook theo thứ tự
- [ ] Rà soát toàn bộ tiêu chí nghiệm thu trong `02-brd.md` (mục 11)
- [ ] Đẩy bản hoàn thiện lên GitHub và kiểm tra lại link GitHub Pages
- **Gate G5:** Reproducible từ README, số liệu trên web khớp hoàn toàn báo cáo.
