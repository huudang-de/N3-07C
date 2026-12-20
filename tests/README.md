# Kiểm thử (`tests/`)

Thư mục chứa các kiểm thử và script xác minh chất lượng cho dự án N3-07C:

- **Kiểm tra chống rò dữ liệu:** xác nhận không trùng `scene` giữa `n0`, `calib`, `pool`, `val`.
- **Kiểm tra chống vòng lặp:** xác nhận miner không nhìn nhãn không đọc bảng nhãn (`sample_annotation`, `instance`, `scene.description`, `GT_TAG`, `CODA_MATCH`).
- **Kiểm thử logic tính chỉ số:** kiểm tra công thức Precision@K, Recall@K, Rare/hour (Lớp A) và tổng hợp trung bình ± độ lệch chuẩn qua 3 seed (Lớp B).
- **Kiểm tra cấu hình & tái lập:** xác nhận chạy lại với cùng seed cho cùng tập `SPLIT_ASSIGN` và `TRAIN_SUBSET`.
- **Auto QC 3D & chuỗi frame:** kiểm tra bất thường cao độ mặt đất (`z`), kích thước cuboid không tự co bất hợp lý khi điểm thưa, và `IoU ≥ 0.7` nếu chiếu kiểm chéo 3D→2D.
