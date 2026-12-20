# N3-07C — Khai thác frame hiếm trong dữ liệu LiDAR

> **RareFrame Miner** — Dự án cá nhân tìm và xếp hạng frame LiDAR hiếm trong nuScenes **mà không nhìn nhãn**, sau đó kiểm chứng độc lập bằng ground truth có sẵn và thực nghiệm huấn luyện trên Google Colab.

| Mục | Nội dung |
|---|---|
| Mã đề | N3-07C |
| Chủ đề gốc | 07 · Data mining tìm ca hiếm |
| Dữ liệu | nuScenes (`v1.0-mini` → `v1.0-trainval`), LT3D (CoRL 2022), CODA (ECCV 2022) |
| Hạ tầng | Google Colab (GPU) + Google Drive |
| Đánh giá Lớp A (khai thác) | Precision@K, Recall@K, ca hiếm tìm được/giờ |
| Đánh giá Lớp B (huấn luyện) | mAP, NDS, AP nhóm lớp ít / > 40 m / mưa & đêm (3 seed) |

## Cấu trúc thư mục

```text
N3-07C/
├── README.md
├── Tài liệu phân tích và thiết kế/
│   ├── 01-tong-quan-du-an.md
│   ├── 02-brd.md
│   ├── 03-mo-hinh-du-an.md
│   ├── 04-mo-hinh-du-lieu.md
│   └── 05-phac-thao-landing-web-demo.md
├── src/             # Source code pipeline & thực nghiệm Colab
├── tests/           # Kiểm thử & xác minh (chống rò dữ liệu, chống vòng lặp, chỉ số)
└── web/
    ├── index.html   # Landing page
    └── demo.html    # Web demo 4 tab (dữ liệu mô phỏng)
```

## Tài liệu

1. [Tổng quan dự án](Tài%20liệu%20phân%20tích%20và%20thiết%20kế/01-tong-quan-du-an.md) — bối cảnh, hướng tiếp cận 2 lớp, ràng buộc Colab.
2. [BRD](Tài%20liệu%20phân%20tích%20và%20thiết%20kế/02-brd.md) — KPI, yêu cầu chức năng/phi chức năng, thiết kế thực nghiệm A / A+ / B / C.
3. [Mô hình dự án](Tài%20liệu%20phân%20tích%20và%20thiết%20kế/03-mo-hinh-du-an.md) — kiến trúc tổng thể, miner không nhìn nhãn, kế hoạch G0–G5.
4. [Mô hình dữ liệu](Tài%20liệu%20phân%20tích%20và%20thiết%20kế/04-mo-hinh-du-lieu.md) — sơ đồ bảng 4 lớp và cấu trúc lưu trữ trên Drive.
5. [Phác thảo Landing page & Web demo](Tài%20liệu%20phân%20tích%20và%20thiết%20kế/05-phac-thao-landing-web-demo.md) — wireframe và cách nối dữ liệu thật từ Colab.

## Hướng dẫn chạy lại trên Google Colab (G0 → G5)

1. **Tải dữ liệu vào Drive (CPU):** [G0_download_data.ipynb](https://colab.research.google.com/github/huudang-de/N3-07C/blob/main/src/data/G0_download_data.ipynb) — tải `v1.0-mini`, `v1.0-trainval` (chỉ rút `samples/LIDAR_TOP` + metadata) và đặt 2 tệp JSON CODA vào `coda/`.
2. **Kiểm tra môi trường GPU (Gate G0):** [G0_colab_setup.ipynb](https://colab.research.google.com/github/huudang-de/N3-07C/blob/main/src/training/G0_colab_setup.ipynb) — train & resume thử Pure-PyTorch `PointPillarsCenterNet` trên `v1.0-mini`.
3. **Chia `scene` & sinh Ground Truth (G1, CPU):** [G1_build_gt_and_splits.ipynb](https://colab.research.google.com/github/huudang-de/N3-07C/blob/main/src/data/G1_build_gt_and_splits.ipynb) — sinh `frame_meta`, `split_assign`, `gt_tag`, `coda_match` (0 trùng `scene`).
4. **Train Base A, Miner không nhìn nhãn & Đánh giá Lớp A (G2+G3, GPU):** [G2_G3_trainA_mine_evalA.ipynb](https://colab.research.google.com/github/huudang-de/N3-07C/blob/main/src/mining/G2_G3_trainA_mine_evalA.ipynb).
5. **Thực nghiệm Lớp B — 4 nhánh × 3 seed (G4, GPU):** [G4_layerB_experiments.ipynb](https://colab.research.google.com/github/huudang-de/N3-07C/blob/main/src/training/G4_layerB_experiments.ipynb) — tự động resume, chấm chính thức `DetectionEval` + lát cắt, xuất `eval_summary.json`.
6. **Nối dữ liệu thật vào Web Demo (G5):** chạy `python -m src.eval.export_web_data ...` xuất `frames.json`, đặt `frames.json` và `eval_summary.json` vào `web/data/` (hoặc bấm nút **📂 Nạp JSON Colab** trên [web/demo.html](web/demo.html)).

## Xem web demo

- Landing page: https://huudang-de.github.io/N3-07C/web/index.html
- Web demo: https://huudang-de.github.io/N3-07C/web/demo.html

Hoặc mở trực tiếp [web/index.html](web/index.html) / [web/demo.html](web/demo.html) bằng trình duyệt (không cần cài đặt).

> **Lưu ý:** Dữ liệu trong web demo hiện là dữ liệu mô phỏng để trình bày luồng hoạt động; phần kết quả huấn luyện (Lớp B) để trống `[ … ]` chờ số đo thật từ Google Colab.

## Giấy phép dữ liệu

Dự án sử dụng nuScenes và CODA theo giấy phép phi thương mại. Không lưu trữ hoặc phát tán lại dữ liệu gốc trong repo này.
