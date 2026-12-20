# N3-07C — Khai thác frame hiếm trong dữ liệu LiDAR
## Tài liệu 4: Mô hình dữ liệu

Mô hình gồm 4 lớp:
1. **Lớp nguồn**: bảng gốc nuScenes và CODA (chỉ đọc).
2. **Lớp ground truth**: nhãn hiếm R1–R4 suy ra từ nhãn người gán.
3. **Lớp mô hình & miner**: các lần huấn luyện, dự đoán, tín hiệu không nhìn nhãn, điểm hiếm.
4. **Lớp đánh giá**: chỉ số khai thác (lớp A) và chỉ số mô hình (lớp B).

> Ranh giới quan trọng: miner không nhìn nhãn chỉ được đọc **FRAME_META**, **PREDICTION**, **FRAME_SIGNAL** và point cloud. Các bảng trong khung "chỉ để chấm" (nhãn, mô tả scene, GT_TAG, CODA_MATCH) không được đưa vào miner.

---

### 1. Lớp nguồn: schema nuScenes (phần dùng tới)
```mermaid
erDiagram
    LOG ||--o{ SCENE : "ghi"
    SCENE ||--o{ SAMPLE : "gồm"
    SAMPLE ||--o{ SAMPLE_DATA : "có"
    SAMPLE ||--o{ SAMPLE_ANNOTATION : "có"
    INSTANCE ||--o{ SAMPLE_ANNOTATION : "xuất hiện"
    CATEGORY ||--o{ INSTANCE : "phân loại"
    VISIBILITY ||--o{ SAMPLE_ANNOTATION : "mức nhìn thấy"
    SAMPLE_DATA }o--|| EGO_POSE : "tư thế xe"
    SAMPLE_DATA }o--|| CALIBRATED_SENSOR : "hiệu chuẩn"
    CALIBRATED_SENSOR }o--|| SENSOR : "loại"

    LOG {
        string token PK
        string location
        string date_captured
    }
    SCENE {
        string token PK
        string log_token FK
        string name
        string description
    }
    SAMPLE {
        string token PK
        string scene_token FK
        bigint timestamp
    }
    SAMPLE_DATA {
        string token PK
        string sample_token FK
        string ego_pose_token FK
        string calibrated_sensor_token FK
        string filename
        bool is_key_frame
    }
    SAMPLE_ANNOTATION {
        string token PK
        string sample_token FK
        string instance_token FK
        string visibility_token FK
        float translation_xyz
        float size_wlh
        float rotation_quat
        int num_lidar_pts
    }
    INSTANCE {
        string token PK
        string category_token FK
    }
    CATEGORY {
        string token PK
        string name
    }
    VISIBILITY {
        string token PK
        string level
    }
    EGO_POSE {
        string token PK
        float translation_xyz
        float rotation_quat
    }
    CALIBRATED_SENSOR {
        string token PK
        string sensor_token FK
    }
    SENSOR {
        string token PK
        string channel
    }
```

| Trường | Vai trò |
|---|---|
| `category.name`, `sample_annotation.*`, `scene.description` | **Chỉ để chấm** (sinh GT) |
| `sample.timestamp`, `log.location`, `sample_data.filename`, `ego_pose`, `calibrated_sensor` | Miner được dùng |

**CODA (nguồn ngoài):** file chú thích dạng COCO, mỗi ảnh có tên file gốc và danh sách box corner case. Phần nuScenes được ghép về `sample_token` qua tên file ảnh camera → `sample_data` → `sample`.

---

### 2. Lớp ground truth & phân chia dữ liệu
```mermaid
erDiagram
    SAMPLE ||--|| FRAME_META : "1-1"
    SAMPLE ||--|| SPLIT_ASSIGN : "1-1"
    SAMPLE ||--o{ OBJECT_GT : "từ annotation"
    CLASS_STAT ||--o{ OBJECT_GT : "tần suất lớp"
    SAMPLE ||--o{ GT_TAG : "nhãn hiếm"
    SAMPLE ||--o| CODA_MATCH : "corner case"

    FRAME_META {
        string sample_token PK
        string scene_token
        string location
        bigint timestamp
        int local_hour
        string lidar_path
        string cam_front_path
    }
    SPLIT_ASSIGN {
        string sample_token PK
        string official_split
        string role
    }
    OBJECT_GT {
        string ann_token PK
        string sample_token FK
        string category_name
        float distance_m
        int num_lidar_pts
        bool is_rare_class
        bool is_far_sparse
    }
    CLASS_STAT {
        string category_name PK
        int n_annotations
        float freq_ratio
        string lt3d_group
        bool is_rare
    }
    GT_TAG {
        string sample_token PK
        string tag_code PK
        float strength
        string evidence
    }
    CODA_MATCH {
        string coda_image_id PK
        string sample_token FK
        int n_corner_objects
        string corner_categories
    }
```

**SPLIT_ASSIGN.role**
| Giá trị | Ý nghĩa |
|---|---|
| `n0` | N₀ frame ngẫu nhiên để train mô hình A |
| `calib` | Tập hiệu chỉnh trọng số miner (vd 10% scene train) |
| `pool` | Phần train còn lại: nơi miner tìm kiếm và đo lớp A |
| `val` | Tập val chính thức, chỉ để đánh giá mô hình (lớp B) |

Phân chia theo **scene** (mọi frame của 1 scene cùng role) để tránh rò dữ liệu giữa các frame liền kề.

**GT_TAG.tag_code:** `R1_RARE_CLASS`, `R2_FAR_SPARSE`, `R3_CROWDED`, `R4_WEATHER_NIGHT`. Luật sinh:
| Tag | Luật trên nhãn |
|---|---|
| R1 | Có `OBJECT_GT.is_rare_class` (lớp thuộc nhóm Few của LT3D hoặc `freq_ratio` < 1%) |
| R2 | Có vật thể `distance_m > 40` và `num_lidar_pts ≤ 5` |
| R3 | Số `OBJECT_GT` của frame ≥ phân vị 95 |
| R4 | `scene.description` chứa "rain" hoặc "night" |

---

### 3. Lớp mô hình & miner
```mermaid
erDiagram
    MODEL_RUN ||--o{ TRAIN_SUBSET : "huấn luyện trên"
    MODEL_RUN ||--o{ PREDICTION : "dự đoán"
    MODEL_RUN ||--o{ FRAME_SIGNAL : "sinh tín hiệu"
    MODEL_RUN ||--o{ MINER_RUN : "làm mắt cho"
    MINER_RUN ||--o{ MINER_SCORE : "chấm"
    FRAME_META ||--o{ PREDICTION : "của frame"
    FRAME_META ||--o{ FRAME_SIGNAL : "của frame"
    FRAME_META ||--o{ MINER_SCORE : "của frame"
    MINER_RUN ||--o{ TRAIN_SUBSET : "chọn frame cho"

    MODEL_RUN {
        string model_run_id PK
        string branch
        int seed
        string framework
        string architecture
        int n_train_frames
        int epochs
        string config_json
        string checkpoint_path
        datetime created_at
    }
    TRAIN_SUBSET {
        string branch PK
        string sample_token PK
        string source
        string miner_run_id FK
    }
    PREDICTION {
        string pred_id PK
        string model_run_id FK
        string sample_token FK
        string class_name
        float score
        float x
        float y
        float z
        float distance_m
        int pts_in_box
    }
    FRAME_SIGNAL {
        string model_run_id PK
        string sample_token PK
        int n_pred
        int n_rare_pred
        int n_uncertain_pred
        int n_unmatched_clusters
        int n_far_sparse_pred
        float near_noise_ratio
        int local_hour
    }
    MINER_RUN {
        string miner_run_id PK
        string miner_type
        string model_run_id FK
        string config_json
        datetime created_at
    }
    MINER_SCORE {
        string miner_run_id PK
        string sample_token PK
        float s_r1
        float s_r2
        float s_r3
        float s_r4
        float rarity_score
        int rank
    }
```

| Bảng | Ghi chú |
|---|---|
| MODEL_RUN.branch | `A`, `A+`, `B`, `C`, `D` (ghi rõ trong `config_json`: dataset train, danh sách lớp khớp taxonomy, giấy phép) |
| TRAIN_SUBSET.source | `random` hoặc `mined` (khi `mined` thì có `miner_run_id`) |
| PREDICTION | Lưu sau NMS với `score ≥ 0.1` để giữ box bất định cho R1′; `pts_in_box` đếm từ point cloud |
| FRAME_SIGNAL | Tổng hợp từ PREDICTION + point cloud; **không** dùng nhãn |
| MINER_RUN.miner_type | `label_free` (không nhìn nhãn, đọc FRAME_SIGNAL) hoặc `label_based` (đọc GT_TAG) |

---

### 4. Lớp đánh giá
```mermaid
erDiagram
    MINER_RUN ||--o{ MINING_METRIC : "đo lớp A"
    MODEL_RUN ||--o{ EVAL_RESULT : "đo lớp B"
    FRAME_META ||--o{ HUMAN_AUDIT : "duyệt mẫu"

    MINING_METRIC {
        string miner_run_id PK
        string selector PK
        string gt_source PK
        string tag_code PK
        int k PK
        float precision_at_k
        float recall_at_k
        float rare_per_hour
        int n_hits
    }
    EVAL_RESULT {
        string model_run_id PK
        string slice PK
        string class_name PK
        float ap
        float map
        float nds
    }
    HUMAN_AUDIT {
        string audit_id PK
        string sample_token FK
        string decision
        float review_seconds
        datetime reviewed_at
    }
```

| Trường | Giá trị / công thức |
|---|---|
| MINING_METRIC.selector | `random` (baseline) hoặc `miner` (pilot) |
| MINING_METRIC.gt_source | `nuscenes` hoặc `coda` |
| MINING_METRIC.tag_code | `R1`…`R4` hoặc `ANY` |
| precision_at_k | `n_hits / K` |
| recall_at_k | `n_hits / tổng frame có GT trong pool` |
| rare_per_hour | `n_hits / (giờ chạy miner + K × t_review / 3600)`; `t_review` = trung bình `HUMAN_AUDIT.review_seconds` |
| EVAL_RESULT.slice | `all`, `dist_0_20`, `dist_20_40`, `dist_40_plus`, `rain`, `night`, `crowded` |
| EVAL_RESULT.class_name | Tên lớp hoặc `ALL` (dòng chứa mAP, NDS) |

**Bảng tổng hợp cho báo cáo lớp B** (view): trung bình ± độ lệch chuẩn của `map`, `nds`, `ap` theo `branch` × `slice` × `class_name`, nhóm qua 3 seed.

---

### 5. Luồng dữ liệu
```mermaid
flowchart LR
    subgraph CHAM["Chỉ để chấm"]
        ANN[Nhãn + mô tả scene] --> OG[OBJECT_GT] --> GT[GT_TAG]
        CODA[CODA] --> CMx[CODA_MATCH]
    end
    META[FRAME_META + SPLIT_ASSIGN] --> TA[MODEL_RUN A]
    TA --> PR[PREDICTION] --> FS[FRAME_SIGNAL] --> MLF[MINER_SCORE label_free]
    GT --> MLB[MINER_SCORE label_based]
    MLF --> MM[MINING_METRIC]
    GT --> MM
    CMx --> MM
    HA[HUMAN_AUDIT] --> MM
    MLF --> TS[TRAIN_SUBSET C]
    MLB --> TSB[TRAIN_SUBSET B]
    META --> TSA[TRAIN_SUBSET A+]
    TS & TSB & TSA --> MR[MODEL_RUN A+, B, C] --> ER[EVAL_RESULT]
```

### 6. Lưu trữ trên Google Drive
| Thư mục | Nội dung | Định dạng |
|---|---|---|
| `nuscenes/v1.0-trainval/` | Metadata JSON | JSON |
| `nuscenes/samples/LIDAR_TOP/` | LiDAR keyframe (không commit, không chia sẻ) | .pcd.bin |
| `coda/` | Chú thích CODA | JSON |
| `tables/` | FRAME_META, SPLIT_ASSIGN, OBJECT_GT, CLASS_STAT, GT_TAG, CODA_MATCH | Parquet |
| `runs/<model_run_id>/` | Checkpoint, cấu hình, log, PREDICTION, FRAME_SIGNAL, EVAL_RESULT | .pth, YAML, Parquet |
| `mining/<miner_run_id>/` | MINER_SCORE, Top-K, MINING_METRIC | Parquet, CSV |
| `audit/` | HUMAN_AUDIT | CSV |
| `reports/` | Bảng tổng hợp, biểu đồ, `frames.json` cho web demo | CSV, PNG, JSON |

- Khoá dùng lại token gốc nuScenes để truy vết.
- Mọi kết quả gắn `model_run_id` hoặc `miner_run_id` để so sánh giữa các lần chạy.
