# Source code (`src/`)

Thư mục chứa mã nguồn pipeline khai thác frame hiếm và thực nghiệm huấn luyện trên Google Colab (theo thiết kế v2 trong `Tài liệu phân tích và thiết kế/`).

## Dự kiến cấu trúc

```text
src/
├── config.yaml        # Ngưỡng GT, trọng số miner, seed, tham số train
├── data/              # Nạp nuScenes, chia scene (n0/calib/pool/val), sinh GT_TAG, ghép CODA
├── mining/            # Trích tín hiệu không nhìn nhãn, chấm điểm & xếp hạng đa dạng scene
├── training/          # Notebook/script train mô hình A, A+, B, C trên Colab + checkpoint Drive
└── eval/              # Tính Precision@K, Recall@K, Rare/hour (Lớp A) và mAP/NDS/AP (Lớp B)
```
