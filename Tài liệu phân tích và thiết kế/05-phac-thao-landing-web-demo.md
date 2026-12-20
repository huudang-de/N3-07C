# N3-07C — Khai thác frame hiếm trong dữ liệu LiDAR
## Tài liệu 5: Phác thảo Landing page & Web demo (v2)

Bản chạy được (HTML tĩnh, không cần cài đặt):
- Landing page: [web/index.html](../web/index.html)
- Web demo: [web/demo.html](../web/demo.html)

> Demo hiện dùng **dữ liệu mô phỏng** (240 keyframe, 30 scene) mô phỏng tách biệt giữa **Ground truth** (nuScenes + CODA) và **tín hiệu không nhìn nhãn** (dự đoán mô hình base A, point cloud, giờ địa phương) để trình bày luồng. Phần thực nghiệm Lớp B mặc định để khung trống `[ … ]` chờ số đo thật từ Google Colab.

---

### 1. Sơ đồ trang
```mermaid
flowchart LR
    L[Landing page] -->|Mở demo| D1[1. Khám phá: GT vs Miner]
    D1 --> D2[2. Duyệt mẫu: đo t_review]
    D1 --> D3[3. Chỉ số · Lớp A]
    D2 -->|t_review| D3
    D3 -->|Tinh chỉnh trọng số| D1
    D3 --> D4[4. Thực nghiệm · Lớp B]
```

### 2. Landing page — các phần
| # | Phần | Nội dung | Mục đích |
|---|---|---|---|
| 1 | Hero | Tiêu đề nêu rõ 2 điểm cốt lõi (tìm không nhìn nhãn + kiểm chứng bằng mô hình 3D), hình BEV chồng dự đoán A (nét liền) lên box nhãn GT (nét đứt) | Hiểu sản phẩm và cách tránh vòng lặp trong 5 giây |
| 2 | Vấn đề | 3 thẻ: bài toán long-tail, tránh vòng lặp đánh giá, chứng minh lợi ích thực tế cho mô hình | Lý do cần thiết kế 2 lớp |
| 3 | Bốn loại ca hiếm & GT | 4 thẻ R1–R4 tách rõ **GT** và **tín hiệu Miner** + 3 thẻ nguồn GT (nuScenes, LT3D, CODA) | Minh bạch ranh giới không nhìn nhãn |
| 4 | Cách hoạt động | 6 bước từ giải nén chọn lọc `LIDAR_TOP` → train A → trích tín hiệu → xếp hạng → Lớp A → Lớp B + công thức điểm | Phương pháp |
| 5 | Kết quả (2 lớp) | Bảng Lớp A (Precision@K, Recall@K nuScenes & CODA, ca hiếm/giờ) + Bảng Lớp B (nhánh A, A+, B, C, cùng số frame, 3 seed) — ô `[ … ]` chờ số thật | Đủ chỉ số đề bài và bằng chứng mô hình |
| 6 | Giới thiệu demo | 4 màn hình + tóm tắt các công thức chỉ số | Dẫn sang demo |
| 7 | Hạ tầng & lộ trình | Google Colab + Drive (~30 GB LiDAR keyframe), PointPillars 1-sweep, checkpoint mỗi epoch, G0–G5 cho dự án cá nhân | Tính khả thi |
| 8 | CTA cuối + footer | Nút mở demo | |

### 3. Web demo — 4 màn hình

**3.1 Khám phá (GT vs Miner)**
```
┌ Thống kê: tổng pool | GT hiếm | khớp CODA | Precision@K (Miner vs Base) | Recall@K | CODA ┐
├──────────────────┬──────────────────────────────────────┬───────────────────────────────┤
│ BỘ LỌC           │ Hạng | Sample | Scene | GT | Miner | │ BEV: ☑ Dự đoán A ☑ Box GT     │
│ ☐ GT R1..R4      │ Điểm | Khớp (Trúng / Báo nhầm / Sót) │ [ Point cloud + 2 lớp box ]   │
│ Trạng thái khớp▼ │ 1  a3f… scene-101  R1 CODA R1 1.4 Hit│ Token, scene, hạng, khớp      │
│ Địa điểm ▼       │ 2  …                                 │ ┌ GT (chỉ chấm) ┬ Miner ────┐ │
│ TRỌNG SỐ MINER   │                                      │ │ R1 animal ×1  │ R1' cụm lạ │ │
│ w_R1..w_R4, β    │                                      │ └───────────────┴────────────┘ │
│ [Xếp hạng lại]   │                                      │                               │
└──────────────────┴──────────────────────────────────────┴───────────────────────────────┘
```
- Cho phép bật/tắt riêng **box dự đoán mô hình A (nét liền)** và **box nhãn GT (nét đứt)** trên BEV.
- Đối chiếu trực tiếp từng frame: **Trúng GT**, **Báo nhầm (FP)**, **Bỏ sót (FN)**, hoặc **khớp CODA**.
- Thay đổi trọng số `w_R1..w_R4`, `β` sẽ chạy lại miner không nhìn nhãn và cập nhật ngay Precision@K / Recall@K.

**3.2 Duyệt mẫu (đo `t_review` — bảng `HUMAN_AUDIT`)**
- Không dùng để tạo ground truth.
- Dùng để tự duyệt nhanh 20–50 mẫu Top-K, đo thời gian trung bình `t_review` (giây/frame) cho công thức `Rare/hour` ở Tab 3, đồng thời phát hiện lỗi tín hiệu/nhiễu trực quan.
- Phím tắt `1/2/3`, `←/→`, lưu trong `localStorage`.

**3.3 Chỉ số · Lớp A (tự động theo GT)**
- So sánh **Baseline (K frame ngẫu nhiên)** vs **Pilot (Miner không nhìn nhãn)** trên cùng tập `pool` tại `K = 20, 50, 100`:
  - **Precision@K** theo GT nuScenes.
  - **Recall@K** theo GT nuScenes và đối chiếu ngoài **CODA**.
  - **Ca hiếm / giờ** = `n_hits / (giờ chạy miner + K × t_review / 3600)` (nút lấy trực tiếp `t_review` vừa đo từ Tab 2).
  - Bảng độ bao phủ từng loại R1–R4 trong Top-K và nút xuất CSV.

**3.4 Thực nghiệm · Lớp B (huấn luyện trên Colab)**
- Trình bày bảng so sánh 4 nhánh (`A`, `A+`, `B`, `C`) với trung bình ± độ lệch chuẩn qua 3 seed theo các lát cắt: tổng thể (`mAP`, `NDS`), nhóm 5 lớp ít, khoảng cách `> 40 m`, cảnh mưa/đêm.
- Mặc định hiển thị khung trống `[ … ]` chờ file `eval_summary.json` từ Colab; có công tắc **Xem bố cục bằng số minh hoạ** (có cảnh báo rõ không phải kết quả thật) để xem trước biểu đồ.

### 4. Phong cách giao diện
| Thành phần | Giá trị |
|---|---|
| Nền / thẻ / viền | `#0f0b1a` / `#171226` / `#2c2445` |
| Màu nhấn | Tím `#8b5cf6` |
| Màu tag | R1 cam `#f59e0b`, R2 xanh ngọc `#22d3ee`, R3 hồng `#f472b6`, R4 xanh dương `#60a5fa`, CODA tím `#a855f7` |
| Box trên BEV | Dự đoán A: nét liền (tím/hồng/xanh ngọc); Box nhãn GT: nét đứt (xanh lá/cam/xanh ngọc) |

### 5. Bước nối dữ liệu thật từ Google Colab
1. Cuối G3, notebook xuất `frames.json` cho tập `pool` (chứa `FRAME_META`, `GT_TAG`, `CODA_MATCH`, `PREDICTION`, `FRAME_SIGNAL`, `MINER_SCORE`) và ảnh BEV/camera nếu muốn hiển thị ảnh thật.
2. Cuối G4, notebook xuất `eval_summary.json` (bảng tổng hợp trung bình ± độ lệch chuẩn qua 3 seed từ `EVAL_RESULT`).
3. Demo tải 2 file JSON trên thay cho dữ liệu mô phỏng.
