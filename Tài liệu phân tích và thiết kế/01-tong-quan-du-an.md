# N3-07C — Khai thác frame hiếm trong dữ liệu LiDAR
## Tài liệu 1: Tổng quan dự án

| Mục | Nội dung |
|---|---|
| Mã đề | N3-07C |
| Khối / Lĩnh vực | Tạo và tìm dữ liệu |
| Chủ đề gốc | 07 · Data mining tìm ca hiếm |
| Dữ liệu | nuScenes (LiDAR + nhãn 3D + metadata); CODA (đối chiếu ngoài) |
| Mức độ | Trung bình |
| Hình thức | Dự án cá nhân · hạ tầng Google Colab · không giới hạn cứng về thời gian |
| Chỉ số đo | Precision@K; số ca hiếm tìm được/giờ (baseline → pilot) + mAP/NDS của mô hình (thực nghiệm huấn luyện) |

---

### 1. Bối cảnh
Mô hình nhận dạng 3D cho xe tự hành học tốt ở tình huống phổ biến nhưng hay sai ở **ca hiếm (long-tail)**: lớp vật thể ít gặp, vật thể xa chỉ có vài điểm LiDAR, cảnh đông, mưa hoặc đêm. Các ca này chiếm tỉ lệ rất nhỏ, nên tìm bằng tay rất tốn thời gian.

### 2. Vấn đề cần giải quyết
1. Cần công cụ **lọc + xếp hạng** frame hiếm từ hàng chục nghìn frame.
2. Cần **ground truth đáng tin** để biết công cụ tìm đúng hay sai — không thể tự đặt luật rồi tự chấm bằng chính luật đó (vòng lặp).
3. Cần chứng minh **việc chọn ca hiếm có ích thật**: thêm ca hiếm vào dữ liệu huấn luyện làm mô hình chính xác hơn.

### 3. Hướng tiếp cận: hai lớp đánh giá
| Lớp | Câu hỏi | Cách trả lời |
|---|---|---|
| **A. Tìm có đúng không?** | Frame công cụ đề xuất có thật sự hiếm? | So với **ground truth có sẵn, nguồn uy tín**: nhãn 3D do con người gán của nuScenes + mô tả scene; đối chiếu thêm với **CODA** (ECCV 2022) → Precision@K, Recall@K, ca hiếm/giờ |
| **B. Tìm ra có ích không?** | Thêm ca hiếm vào train có giúp mô hình tốt hơn? | **Thực nghiệm huấn luyện**: mô hình base vs mô hình có thêm ca hiếm, **cùng số lượng frame** → so sánh mAP, NDS, AP theo lớp/khoảng cách/điều kiện |

**Cách tránh vòng lặp ở lớp A:** công cụ khai thác chính (*miner không nhìn nhãn*) chỉ dùng point cloud, dự đoán của mô hình base và metadata không phải nhãn (thời gian, địa điểm). Nhãn người gán chỉ dùng để **chấm điểm**, không dùng để **chọn**.

### 4. Bốn loại ca hiếm và ground truth tương ứng
| Mã | Loại | Ground truth (từ nhãn người gán) | Tín hiệu miner dùng (không nhìn nhãn) |
|---|---|---|---|
| R1 | Lớp hiếm | Frame có vật thể thuộc nhóm **Few** theo LT3D (CoRL 2022) hoặc lớp chiếm < 1% nhãn nuScenes | Mô hình base dự đoán lớp ít gặp; dự đoán có độ tin cậy thấp/không chắc; cụm điểm không khớp box nào |
| R2 | Vật thể xa, ít điểm | Có box nhãn cách xe > 40 m và `num_lidar_pts` ≤ 5 | Box dự đoán > 40 m có ít điểm bên trong |
| R3 | Cảnh đông | Số box nhãn trong frame ≥ phân vị 95 | Số box dự đoán / số cụm điểm ≥ phân vị 95 |
| R4 | Mưa / đêm | `scene.description` chứa "rain" / "night" | Nhiễu điểm gần cảm biến (mưa); giờ địa phương từ timestamp + địa điểm (đêm) |

### 5. Mục tiêu
| # | Mục tiêu | Cách đo |
|---|---|---|
| G1 | Pipeline gắn ground truth R1–R4 cho toàn bộ keyframe | 100% keyframe có nhãn GT |
| G2 | Miner không nhìn nhãn xếp hạng frame theo điểm hiếm | Có Top-K cho từng loại |
| G3 | Miner tìm đúng hơn chọn ngẫu nhiên | Precision@K pilot > baseline (mục tiêu ≥ 0.6 tại K=100) |
| G4 | Tăng năng suất tìm ca hiếm | Ca hiếm/giờ pilot ≥ 3× baseline |
| G5 | Chọn ca hiếm giúp mô hình tốt hơn | mAP/NDS và AP nhóm hiếm của mô hình có ca hiếm > mô hình base, chênh lệch lớn hơn dao động giữa các seed |

> Các ngưỡng mục tiêu là giả định ban đầu, chốt lại sau bước khám phá dữ liệu.

### 6. Phạm vi
**Trong phạm vi**
- Keyframe nuScenes `v1.0-trainval` (khai thác trên tập train, đánh giá mô hình trên tập val); `v1.0-mini` để thử nhanh.
- Gắn GT R1–R4, miner không nhìn nhãn, miner theo nhãn (dùng cho thực nghiệm huấn luyện), đối chiếu CODA.
- Huấn luyện PointPillars (hoặc CenterPoint) trên Colab với tập con, so sánh các nhánh dữ liệu.
- Web demo trình bày kết quả.

**Ngoài phạm vi**
- Gán nhãn mới; dùng ảnh camera để huấn luyện; triển khai production.
- Đạt mAP ngang các bài báo (do dùng tập con và 1 sweep để vừa Colab).

### 7. Ràng buộc hạ tầng (Colab)
| Ràng buộc | Cách xử lý |
|---|---|
| Phiên Colab giới hạn thời gian, có thể ngắt | Lưu checkpoint lên Google Drive mỗi epoch, train tiếp được |
| Ổ đĩa giới hạn; bộ trainval đầy đủ khoảng 300 GB (gồm camera) | Tải từng blob, chỉ giải nén `samples/LIDAR_TOP` + metadata rồi xoá file nén; ước tính ~30 GB (cần kiểm tra) |
| GPU một card (T4/L4/A100 tuỳ gói) | Dùng tập con (vd 6.000 frame train), 1 sweep LiDAR, số epoch vừa phải |
| Tải nuScenes cần tài khoản | Đăng ký tài khoản nuScenes, tải theo hướng dẫn chính thức |

### 8. Sản phẩm bàn giao
1. Mã nguồn (notebook Colab + module Python) và hướng dẫn chạy lại.
2. Bảng GT R1–R4, điểm miner và Top-K cho toàn bộ keyframe train.
3. Báo cáo lớp A: Precision@K, Recall@K, ca hiếm/giờ (baseline → pilot), đối chiếu CODA.
4. Báo cáo lớp B: bảng mAP/NDS/AP theo nhánh dữ liệu, nhiều seed.
5. Landing page + web demo.
6. Bộ tài liệu phân tích và thiết kế (01–05).

### 9. Rủi ro chính
| Rủi ro | Ảnh hưởng | Giảm thiểu |
|---|---|---|
| Lớp hiếm (động vật, xe đẩy…) không có trong 10 lớp đánh giá chuẩn của nuScenes | Lớp B không đo được R1 trực tiếp | Báo cáo AP các lớp ít trong 10 lớp chuẩn (construction_vehicle, bicycle, motorcycle, trailer, bus); tuỳ chọn đánh giá 18 lớp theo LT3D |
| CODA chỉ có 134 cảnh nuScenes, không gán nhãn đầy đủ | Precision theo CODA chỉ là cận dưới | Dùng CODA để đo Recall@K (bổ trợ), GT chính là nhãn nuScenes |
| Chênh lệch giữa các nhánh nhỏ hơn dao động ngẫu nhiên | Kết luận sai | Chạy 3 seed, báo cáo trung bình ± độ lệch chuẩn |
| Colab ngắt phiên, thiếu dung lượng | Chậm tiến độ | Checkpoint trên Drive, chỉ giữ LiDAR keyframe |
| Khó cài OpenPCDet/mmdetection3d trên Colab | Chặn lớp B | Thử cài ở giai đoạn 0, chọn framework cài được |
