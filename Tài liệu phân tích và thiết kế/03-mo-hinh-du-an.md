# N3-07C — Khai thác frame hiếm trong dữ liệu LiDAR
## Tài liệu 3: Mô hình dự án

---

### 1. Kiến trúc tổng thể
```mermaid
flowchart TD
    subgraph SRC["Nguồn dữ liệu"]
        NS[nuScenes metadata + nhãn 3D]
        LD[LiDAR keyframe .pcd.bin]
        CO[CODA phần nuScenes]
    end

    subgraph GT["1. Ground truth"]
        GTR[Luật GT R1–R4 trên nhãn]
        CM[Ghép CODA → sample_token]
    end

    subgraph MA["2. Mô hình base A"]
        TA[Train trên N0 frame ngẫu nhiên]
        INF[Suy luận trên phần train còn lại]
    end

    subgraph MN["3. Miner"]
        UL[Miner không nhìn nhãn: dự đoán + point cloud + giờ]
        LB[Miner theo nhãn: luật GT]
        RK[Chấm điểm + xếp hạng đa dạng scene]
    end

    subgraph EA["4. Đánh giá lớp A"]
        PK[Precision@K · Recall@K · Rare/hour]
    end

    subgraph EB["5. Thực nghiệm lớp B"]
        SUB[Tập train A+, B, C cùng kích thước]
        TR[Train 3 seed mỗi nhánh]
        EV[mAP · NDS · AP theo lớp / khoảng cách / điều kiện]
    end

    NS --> GTR
    CO --> CM
    NS --> TA
    LD --> TA --> INF --> UL
    LD --> UL
    GTR --> LB
    UL --> RK
    LB --> RK
    RK --> PK
    GTR --> PK
    CM --> PK
    RK --> SUB --> TR --> EV
    PK --> RP[Báo cáo + web demo]
    EV --> RP
```

### 2. Miner không nhìn nhãn
Đầu vào cho mỗi frame `f`: point cloud LiDAR, các box dự đoán của mô hình A (lớp, độ tin cậy, vị trí), timestamp và địa điểm. **Không** đọc box nhãn và mô tả scene.

| Loại | Tín hiệu | Cường độ `s_i(f)` ∈ [0,1] |
|---|---|---|
| R1' lớp hiếm | (a) có dự đoán thuộc lớp ít gặp; (b) dự đoán không chắc chắn (độ tin cậy 0.2–0.5); (c) cụm điểm phía trên mặt đường không nằm trong box nào | Kết hợp chuẩn hoá của (a), (b), (c) |
| R2' xa ít điểm | Box dự đoán cách xe > 40 m có ≤ 5 điểm bên trong (đếm từ point cloud) | Số box như vậy / max toàn tập |
| R3' cảnh đông | Số box dự đoán (độ tin cậy > 0.3) | Phân vị trong toàn tập |
| R4' mưa / đêm | Mưa: tỉ lệ điểm nhiễu rời rạc trong bán kính 3 m quanh xe; đêm: giờ địa phương 19h–6h (từ timestamp + múi giờ của địa điểm) | Chuẩn hoá theo phân vị |

```
score(f) = Σ w_i · s_i(f)  +  β · max(0, số_loại_vượt_ngưỡng(f) − 1)
```
- Mặc định `w = (1.0, 0.8, 0.6, 0.7)`, `β = 0.3`; có thể tinh chỉnh trên **tập hiệu chỉnh riêng** (vd 10% scene train), rồi khoá lại trước khi đo trên phần còn lại để không "học thuộc" GT.
- **Quy tắc gộp box → frame:** dùng `Max` cho bất định/cụm lạ (R1′) để bắt frame có 1 vật rất lạ; đếm/tỉ lệ cho xa ít điểm (R2′); phân vị số box cho cảnh đông (R3′) — không dùng `Sum` cho điểm tổng vì sẽ thiên về frame đông xe. Điểm confidence chỉ dùng để **xếp hạng**, không coi là xác suất đúng.
- **Giữ box bất định:** lưu `PREDICTION` sau NMS với `score threshold` thấp (≥ 0.1) để không làm mất các box `0.2–0.5` mà R1′ cần dùng.
- **Đa dạng khi chọn Top-K / Top-M:** ngoài phạt trùng scene (`× 0.85^số frame cùng scene đã chọn`), áp thêm **giãn thời gian tối thiểu `Δt ≥ 3 s`** giữa hai frame được chọn để tránh lặp cùng một đoạn đường.
- **Điều kiện dừng vòng lặp:** dừng khi hết ngân sách hoặc 2 vòng liên tiếp mức tăng < 1 điểm %.

**Miner theo nhãn** dùng chính luật GT (Tài liệu 4) để chấm điểm. Trên lớp A nó luôn đúng (vì nó là GT), nên chỉ dùng để chọn dữ liệu cho nhánh B.

### 3. Mô hình đánh giá
**Lớp A — khai thác**
| | Baseline | Pilot |
|---|---|---|
| Cách chọn | K frame ngẫu nhiên (seed cố định) | Top-K của miner không nhìn nhãn |
| Tập đo | Phần train ngoài N₀ và ngoài tập hiệu chỉnh | ← |
| GT | Nhãn nuScenes (R1–R4) + CODA | ← |
| Chỉ số | Precision@K, Recall@K, Rare/hour với K ∈ {50, 100, 500} | ← |

**Lớp B — huấn luyện**
```mermaid
flowchart LR
    P[Tập train nuScenes] --> N0[N0 ngẫu nhiên]
    P --> R[Phần còn lại]
    N0 --> A[Nhánh A]
    R -->|M ngẫu nhiên| Ap[Nhánh A+]
    R -->|Top-M miner theo nhãn| B[Nhánh B]
    R -->|Top-M miner không nhìn nhãn| C[Nhánh C]
    N0 --> Ap & B & C
    A & Ap & B & C --> V[Đánh giá trên val chính thức]
```
| Thiết lập | Giá trị gợi ý |
|---|---|
| Mô hình | PointPillars + CenterHead (`PointPillarsCenterNet`) — nhẹ, phù hợp Colab GPU T4 |
| Framework | Pure PyTorch (`src/training/pointpillars.py`) + đánh giá bằng `nuscenes-devkit` chính thức *(đổi từ OpenPCDet sau kiểm tra G0 do Colab chạy Python 3.13 + CUDA 13.0 không tương thích `spconv`)* |
| Đầu vào | 1 sweep LiDAR (chỉ keyframe) để tiết kiệm dung lượng |
| N₀ / M | 4.000 / 2.000 frame |
| Epoch | 20 (chốt sau khi đo thời gian 1 epoch) |
| Seed | 3 seed mỗi nhánh |
| Số lần train | A, A+, B, C × 3 = 12 lần (+ D nếu làm) |

Có thể thử thêm tỉ lệ trộn (vd M gồm 50% ca hiếm + 50% ngẫu nhiên) để xem chọn toàn ca hiếm có làm hỏng các lớp phổ biến không.

### 4. Phương pháp thực hiện
CRISP-DM rút gọn, mỗi vòng có điểm kiểm tra:
```mermaid
flowchart LR
    A[Hiểu bài toán] --> B[Khám phá dữ liệu]
    B --> C[GT + đặc trưng]
    C --> D[Mô hình A + miner]
    D --> E[Đánh giá lớp A]
    E -->|Chỉnh tín hiệu trên tập hiệu chỉnh| D
    E --> F[Thực nghiệm lớp B]
    F --> G[Báo cáo + demo]
```

### 5. Kế hoạch (dự án cá nhân, tiến độ linh hoạt)
| Giai đoạn | Thời lượng ước tính | Công việc | Đầu ra | Điểm kiểm tra |
|---|---|---|---|---|
| G0. Chuẩn bị | 1 tuần | Đăng ký nuScenes, cài devkit và framework 3D trên Colab, chạy thử `v1.0-mini` | Notebook môi trường | Train thử được 1 epoch trên mini |
| G1. Dữ liệu & GT | 1–2 tuần | Tải chọn lọc LiDAR trainval lên Drive; EDA; sinh `GT_TAG`; ghép CODA | Bảng GT, notebook EDA | Thống kê tỉ lệ R1–R4 hợp lý |
| G2. Mô hình A | 1–2 tuần | Train A (3 seed), suy luận trên phần train còn lại | Checkpoint A, bảng dự đoán | mAP của A trên val |
| G3. Miner & lớp A | 2 tuần | Tín hiệu R1'–R4', chấm điểm, hiệu chỉnh, đo Precision/Recall/Rare-hour, đo t_review | Top-K, báo cáo lớp A | Pilot > baseline |
| G4. Lớp B | 2–3 tuần | Tạo tập A+, B, C; train 9 lần; đánh giá | Bảng kết quả lớp B | Đủ 3 seed mỗi nhánh |
| G5. Trình bày | 1 tuần | Nối dữ liệu thật vào web demo, báo cáo, slide | Bộ bàn giao | Đủ tiêu chí nghiệm thu BRD |

```mermaid
flowchart LR
    G0 --> G1 --> G2 --> G3 --> G4 --> G5
    G3 -.vòng hiệu chỉnh.-> G3
```

### 6. Vai trò (dự án cá nhân)
Một người đảm nhận tất cả; tách vai trò để tự kiểm tra:
| Vai trò | Việc chính |
|---|---|
| Quản lý dự án | Kế hoạch, theo dõi tiến độ, nhật ký thực nghiệm |
| Data Engineer | Tải dữ liệu, pipeline GT, đặc trưng |
| ML Engineer | Train mô hình, suy luận, quản lý checkpoint |
| Data Scientist | Miner, chỉ số, phân tích thống kê |
| Người duyệt | Đo t_review, kiểm tra trực quan Top-K |
| Người phản biện (giảng viên/bạn) | Góp ý thiết kế thực nghiệm trước G4 |

### 7. Quy trình làm việc trên Colab
```mermaid
flowchart LR
    D[(Google Drive)] -->|mount| C[Phiên Colab]
    C -->|đọc LiDAR, cấu hình| T[Train / suy luận]
    T -->|checkpoint mỗi epoch| D
    T -->|kết quả, log| D
    C -->|ngắt phiên| R[Mở lại, train tiếp từ checkpoint]
    R --> T
```
- Mỗi lần chạy có `run_id`, lưu cấu hình + seed + phiên bản thư viện vào Drive.
- Lưu bảng kết quả dạng Parquet nhỏ gọn; không lưu lại point cloud trung gian.

### 8. Công nghệ
| Lớp | Công cụ |
|---|---|
| Hạ tầng | Google Colab (GPU), Google Drive |
| Dữ liệu | `nuscenes-devkit`, `pandas`, `numpy`, `pyarrow` |
| Mô hình 3D | OpenPCDet hoặc mmdetection3d · PointPillars |
| Point cloud | `numpy`, `open3d` (tuỳ chọn) |
| Theo dõi thực nghiệm | File log + CSV trên Drive (hoặc Weights & Biases bản miễn phí) |
| Trình bày | Landing page + web demo HTML tĩnh |

### 9. Kiểm soát chất lượng
- **Chống rò dữ liệu:** kiểm tra tự động rằng tập train các nhánh không chứa scene của val.
- **Chống vòng lặp:** kiểm tra mã của miner không gọi tới bảng nhãn/mô tả scene.
- **Ý nghĩa thống kê:** báo cáo trung bình ± độ lệch chuẩn qua 3 seed; chỉ kết luận khi chênh lệch vượt dao động.
- **Kiểm tra trực quan:** xem tay 20 frame Top-K mỗi loại để phát hiện lỗi luật hoặc lỗi tín hiệu.
- **Phân tích 4 nguồn lỗi:** khi giải thích kết quả kém, tách rõ: (1) thiếu/sai nhãn GT, (2) dữ liệu cảm biến/hiệu chuẩn, (3) lệch ngưỡng score/NMS, (4) lỗi thật của mô hình.
