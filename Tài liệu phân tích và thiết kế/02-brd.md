# N3-07C — Khai thác frame hiếm trong dữ liệu LiDAR
## Tài liệu 2: BRD (Business Requirements Document)

| Phiên bản | Ngày | Thay đổi |
|---|---|---|
| 1.0 | 20/12/2026 | Bản đầu: đánh giá bằng người duyệt |
| 2.0 | 20/12/2026 | Đánh giá bằng ground truth có sẵn (nuScenes, CODA) + thực nghiệm huấn luyện; dự án cá nhân trên Colab |

---

### 1. Mục đích tài liệu
Xác định yêu cầu cho công cụ khai thác frame hiếm trong nuScenes và hai lớp đánh giá: (A) độ chính xác khi tìm, so với ground truth có sẵn; (B) mức đóng góp vào độ chính xác mô hình, qua thực nghiệm huấn luyện.

### 2. Mục tiêu và KPI
| Mã | Mục tiêu | KPI | Baseline | Mục tiêu pilot |
|---|---|---|---|---|
| BO-1 | Tìm đúng ca hiếm | Precision@K (K = 50, 100, 500) so với GT | Chọn ngẫu nhiên ≈ tỉ lệ ca hiếm trong dữ liệu | ≥ 0.6 tại K=100 |
| BO-2 | Tìm nhanh | Ca hiếm tìm được/giờ | Chọn ngẫu nhiên | ≥ 3× baseline |
| BO-3 | Không bỏ sót | Recall@K theo GT nuScenes và theo CODA | Ngẫu nhiên | > baseline |
| BO-4 | Có ích cho mô hình | ΔmAP, ΔNDS, ΔAP nhóm hiếm (nhánh có ca hiếm − nhánh base) | 0 | > 0 và > độ lệch chuẩn giữa các seed |
| BO-5 | Tái lập được | Chạy lại notebook cho cùng kết quả | — | 100% |

### 3. Ground truth
| Nguồn | Độ tin cậy | Dùng cho |
|---|---|---|
| Nhãn 3D nuScenes (người gán, có quy trình kiểm tra của nhà cung cấp dữ liệu) | Cao | GT cho R1, R2, R3 |
| `scene.description` nuScenes (người gán viết) | Trung bình – cao | GT cho R4 (mưa/đêm) |
| Phân nhóm lớp Many/Medium/Few của **LT3D** (Peri et al., CoRL 2022) | Cao (bài báo) | Danh sách lớp hiếm cho R1 |
| **CODA** (Li et al., ECCV 2022), phần nuScenes 134 cảnh | Cao nhưng không đầy đủ | Đối chiếu ngoài: Recall@K của các cảnh corner case |

**Nguyên tắc chống vòng lặp:** thông tin dùng để tạo GT (nhãn box, mô tả scene) **không được** đưa vào miner không nhìn nhãn.

### 4. Định nghĩa chỉ số
**Lớp A — khai thác**
```
Precision@K = (số frame trong Top-K có GT hiếm) / K
Recall@K    = (số frame có GT hiếm nằm trong Top-K) / (tổng số frame có GT hiếm)
Rare/hour   = (số frame hiếm đúng trong Top-K) / (giờ chạy miner + giờ duyệt K frame)
```
- Giờ duyệt K frame = K × t_review; **t_review** đo thật một lần bằng cách tự duyệt ~50 frame trong web demo.
- Baseline: K frame ngẫu nhiên (seed cố định), thời gian chạy miner ≈ 0.
- Tính riêng cho từng loại R1–R4 và cho danh sách tổng hợp.

**Lớp B — huấn luyện**
- mAP, NDS theo bộ đánh giá chính thức nuScenes (10 lớp).
- AP theo lớp, nhất là các lớp ít: construction_vehicle, bicycle, motorcycle, trailer, bus.
- AP theo khoảng cách (0–20 m, 20–40 m, > 40 m).
- mAP trên các nhóm cảnh trong val: mưa, đêm, cảnh đông.
- Mỗi nhánh chạy 3 seed; báo cáo trung bình ± độ lệch chuẩn.

### 5. Yêu cầu chức năng (FR)
**Dữ liệu & ground truth**
| Mã | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-01 | Nạp metadata nuScenes qua devkit; hỗ trợ `v1.0-mini`, `v1.0-trainval` | Must |
| FR-02 | Tải và giải nén chọn lọc chỉ LiDAR keyframe trên Colab, lưu Google Drive | Must |
| FR-03 | Sinh GT R1–R4 cho mọi keyframe theo luật trên nhãn (bảng `GT_TAG`) | Must |
| FR-04 | Ghép ảnh CODA phần nuScenes với `sample_token` và LiDAR keyframe | Should |

**Miner**
| Mã | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-05 | Huấn luyện mô hình base (nhánh A) và chạy suy luận trên phần còn lại của tập train | Must |
| FR-06 | Trích tín hiệu không nhìn nhãn: dự đoán (lớp, độ tin cậy, khoảng cách, số điểm trong box), thống kê point cloud, giờ địa phương | Must |
| FR-07 | Tính điểm hiếm cho R1'–R4' và điểm tổng; xếp hạng có ưu tiên đa dạng scene | Must |
| FR-08 | Miner theo nhãn (dùng luật GT) để chọn dữ liệu cho nhánh B | Must |
| FR-09 | Xuất Top-K từng loại và tổng hợp (CSV/Parquet) | Must |

**Đánh giá lớp A**
| Mã | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-10 | Tính Precision@K, Recall@K, Rare/hour cho baseline ngẫu nhiên và miner | Must |
| FR-11 | Tính Recall@K theo CODA | Should |
| FR-12 | Công cụ duyệt nhỏ trong web demo để đo t_review và kiểm tra trực quan | Should |

**Thực nghiệm huấn luyện (lớp B)**
| Mã | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-13 | Tạo các tập train cùng kích thước theo thiết kế ở mục 7 | Must |
| FR-14 | Huấn luyện PointPillars (hoặc CenterPoint) cùng cấu hình cho mọi nhánh, 3 seed | Must |
| FR-15 | Đánh giá trên tập val chính thức và các nhóm cảnh con | Must |
| FR-16 | Checkpoint lên Drive mỗi epoch, train tiếp được khi Colab ngắt | Must |
| FR-17 | Đánh giá 18 lớp theo LT3D | Could |

**Trình bày**
| Mã | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-18 | Web demo hiển thị Top-K, GT, chỉ số lớp A và bảng kết quả lớp B | Should |
| FR-19 | Toàn bộ ngưỡng, trọng số, seed lưu trong file cấu hình | Must |

### 6. Yêu cầu phi chức năng (NFR)
| Mã | Yêu cầu |
|---|---|
| NFR-01 | Chạy hoàn toàn trên Google Colab + Google Drive |
| NFR-02 | Một lần huấn luyện một nhánh ≤ một phiên Colab hoặc train tiếp được từ checkpoint |
| NFR-03 | Tái lập: cố định seed, phiên bản dữ liệu, phiên bản thư viện, cấu hình |
| NFR-04 | Tuân thủ giấy phép nuScenes và CODA (phi thương mại), không phát tán lại dữ liệu gốc |
| NFR-05 | Không rò dữ liệu: khai thác chỉ trên tập train, đánh giá trên val |

### 7. Thiết kế thực nghiệm huấn luyện
| Nhánh | Tập train (tổng N₀ + M frame) | Ý nghĩa |
|---|---|---|
| **A · Base** | N₀ ngẫu nhiên | Mô hình base; cũng dùng làm "mắt" cho miner không nhìn nhãn |
| **A+ · Base mở rộng** | N₀ + M ngẫu nhiên | **Baseline công bằng** (cùng số frame với B, C) |
| **B · Ca hiếm theo nhãn** | N₀ + M frame Top-M của miner theo nhãn | Lợi ích khi đã có nhãn (tuyển chọn lại dữ liệu) |
| **C · Ca hiếm không nhìn nhãn** | N₀ + M frame Top-M của miner không nhìn nhãn | Lợi ích khi dữ liệu mới chưa có nhãn |
| D · Trần (tuỳ chọn) | Toàn bộ tập train | Mức trên để tham chiếu |

- Giá trị gợi ý: N₀ = 4.000, M = 2.000 (chọn từ phần train còn lại, không trùng N₀).
- So sánh chính: **B vs A+** và **C vs A+**.
- Cùng kiến trúc, số epoch, lịch learning rate, augmentation, seed.

### 8. Quy tắc nghiệp vụ (BR)
| Mã | Quy tắc |
|---|---|
| BR-01 | Đơn vị phân tích là keyframe (sample) có nhãn |
| BR-02 | Một frame có thể có nhiều tag; frame "hiếm" khi có ≥ 1 tag GT |
| BR-03 | Ngưỡng GT sau hiệu chỉnh EDA G1: R1 = lớp `< 0.25%` nhãn + nhóm đuôi LT3D (bỏ `pushable_pullable`, `construction_worker`); R2 = vật thể `> 40 m` có `1 ≤ num_lidar_pts ≤ 5` và số vật thể như vậy trong frame `≥ P95` (tập train); R3 `≥ P95`; R4 khớp nguyên từ (`\brain\w*\b`, `\bnight\w*\b`) |
| BR-04 | Miner không nhìn nhãn không được đọc `sample_annotation`, `instance`, `scene.description` |
| BR-05 | Các nhánh thực nghiệm phải cùng số frame train |
| BR-06 | Chỉ kết luận "có ích" khi chênh lệch > độ lệch chuẩn giữa các seed |

**Nhật ký hiệu chỉnh ngưỡng từ EDA G1 (`v1.0-trainval`, 34.149 keyframe, 134/134 CODA khớp):**
| Loại | Trước hiệu chỉnh | Sau hiệu chỉnh | Vấn đề phát hiện trên dữ liệu thật & hướng sửa |
|---|---|---|---|
| R1 | `18.263` (`53.48%`) | **`6.255` (`18.32%`)** | `pushable_pullable` (2.18%), `bicycle` (0.97%), `construction_worker` (0.82%) quá dày → hạ ngưỡng `1% → 0.25%`, giữ 10 lớp đuôi hiếm thật (`debris`, `child`, `bus.bendy`, `stroller`, `animal`, `police_officer`, `police`, `wheelchair`, `personal_mobility`, `ambulance`) |
| R2 | `32.418` (`94.93%`) | **`2.087` (`6.11%`)** | Gồm `142.654` box `0` điểm bị che khuất (`313.600 → 170.946` box `1–5` điểm) và hầu như frame nào cũng có ≥ 1 box xa → bỏ box `0` điểm và áp ngưỡng `≥ P95` số box xa-ít-điểm/frame trên tập train |
| R3 | `1.669` (`4.89%`) | **`1.669` (`4.89%`)** | Đúng chuẩn P95, giữ nguyên |
| R4 | `10.015` (`29.33%`) | **`10.015` (`29.33%`)** | Đổi sang regex nguyên từ `\brain\w*\b`, `\bnight\w*\b` — xác nhận không có lỗi bắt nhầm `"train"`/`"drain"`, tỉ lệ thật ~29.3% |

### 9. Luồng nghiệp vụ chính
```mermaid
flowchart TD
    A[nuScenes train] --> B[Sinh GT R1–R4 từ nhãn]
    A --> C[Chọn ngẫu nhiên N0 → train mô hình A]
    C --> D[Suy luận A trên phần train còn lại]
    D --> E[Miner không nhìn nhãn → Top-K]
    B --> F[Miner theo nhãn → Top-K]
    E --> G[Lớp A: Precision@K, Recall@K, Rare/hour so với GT + CODA]
    B --> G
    E --> H[Tập train C]
    F --> I[Tập train B]
    A --> J[Tập train A+ ngẫu nhiên]
    H & I & J --> K[Train 3 seed mỗi nhánh]
    K --> L[Lớp B: mAP, NDS, AP trên val]
    G & L --> M[Báo cáo + demo]
```

### 10. Giả định & ràng buộc
- Nhãn nuScenes được coi là đúng; mô tả scene phản ánh đủ mưa/đêm (kiểm tra mẫu).
- Có tài khoản nuScenes và đủ dung lượng Google Drive cho LiDAR keyframe (~30 GB, cần kiểm tra).
- Dùng 1 sweep LiDAR và tập con nên mAP tuyệt đối thấp hơn bài báo; điều quan trọng là **so sánh tương đối** giữa các nhánh.

### 11. Tiêu chí nghiệm thu
- [ ] 100% keyframe train có GT R1–R4.
- [ ] Có Precision@K, Recall@K, Rare/hour cho baseline và miner, từng loại và tổng hợp.
- [ ] Có kết quả đối chiếu CODA (hoặc ghi rõ lý do không ghép được).
- [ ] Có bảng mAP/NDS/AP cho các nhánh A, A+, B, C, mỗi nhánh 3 seed.
- [ ] Kết luận rõ việc chọn ca hiếm có giúp mô hình tốt hơn không, kể cả khi kết quả là không.
- [ ] Chạy lại notebook theo README ra cùng kết quả.
