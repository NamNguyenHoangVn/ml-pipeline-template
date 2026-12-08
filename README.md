# End-to-End Machine Learning Pipeline Template

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Bộ khung (**End-to-End Machine Learning Pipeline**) chuẩn chỉnh bằng `scikit-learn`, hỗ trợ cả bài toán **Phân loại (Classification)** và **Hồi quy (Regression)**. Chỉ cần chỉnh sửa **4 dòng cấu hình** là có thể chạy trọn vẹn quy trình từ làm sạch dữ liệu, EDA, tiền xử lý, so sánh 5 thuật toán bằng K-Fold Cross-Validation, tinh chỉnh siêu tham số tự động cho đến xuất mô hình `.pkl`.Pipeline được thiết kế cho Supervised learning. 

---

## Tính năng nổi bật

- **Cấu hình tối giản**: Chuyển đổi linh hoạt giữa bài toán `classification` và `regression` hoặc thay đổi dataset/model chỉ với 4 biến cấu hình ở đầu file.
- **Chạy thử ngay không cần dữ liệu ngoài**: Tích hợp sẵn bộ sinh dữ liệu giả lập (`CSV_PATH = None`) để kiểm tra pipeline ngay lập tức.
- **EDA tự động**: Thống kê mô tả, kiểm tra dữ liệu khuyết (`NaN`), trực quan hóa phân phối biến mục tiêu và ma trận tương quan (Correlation Heatmap).
- **Chống Data Leakage**: Toàn bộ bước Feature Engineering, Imputation, Scaling (`StandardScaler`) và Encoding (`OneHotEncoder`) được đóng gói trong `sklearn.pipeline.Pipeline` và `ColumnTransformer`.
- **Đua ngựa 5 mô hình Baseline (5-Fold CV)**: So sánh khách quan bằng `f1_weighted` (Classification) hoặc `r2` (Regression) với 5 thuật toán phổ biến:
  - Linear / Logistic Regression (`LogisticRegression` / `Ridge`)
  - Random Forest
  - Gradient Boosting
  - Support Vector Machine (`SVM` / `SVR`)
  - K-Nearest Neighbors (`KNN`)
- **Tinh chỉnh siêu tham số thông minh**: Tự động chọn `GridSearchCV` (khi số tổ hợp $\le 25$) hoặc `RandomizedSearchCV` (khi số tổ hợp $> 25$), đi kèm **chốt chặn an toàn** — chỉ cập nhật mô hình nếu điểm K-Fold thực sự vượt qua Baseline.
- **Diễn giải & Đóng gói**: Trích xuất Top 10 đặc trưng quan trọng nhất (`feature_importances_` hoặc `coef_`) và lưu toàn bộ pipeline ra file `best_ml_pipeline.pkl` bằng `joblib`.

---

## Quy trình hoạt động

```mermaid
flowchart LR
    A[1. Nạp & Làm sạch] --> B[2. EDA & Biểu đồ]
    B --> C[3. Chia Train/Test 80/20]
    C --> D[4. Feature Engineering & Pipeline]
    D --> E[5. Benchmark 5 mô hình 5-Fold CV]
    E --> F[6. Tuning & Chốt chặn an toàn]
    F --> G[7. Đánh giá Test & Xuất .pkl]
```

---

## Cấu trúc thư mục

```text
ml-pipeline-template/
├── ml_pipeline.py      # Script chính chứa toàn bộ 7 bước ML Pipeline
├── requirements.txt    # Danh sách thư viện cần thiết
├── LICENSE             # Giấy phép MIT
├── .gitignore          # Loại trừ cache, môi trường ảo và file mô hình .pkl
└── README.md           # Tài liệu hướng dẫn sử dụng
```

---

## Cài đặt

1. **Clone repository:**

   ```bash
   git clone https://github.com/NamNguyenHoangVn/ml-pipeline-template.git
   cd ml-pipeline-template
   ```

2. **Tạo môi trường ảo (khuyến nghị) và cài đặt thư viện:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Trên Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

---

## Hướng dẫn sử dụng

### 1. Chỉnh sửa cấu hình trong `ml_pipeline.py`

Mở `ml_pipeline.py` và điều chỉnh 4 tham số tại khu vực **CẤU HÌNH CHUNG**:

| Biến | Mô tả | Giá trị hợp lệ / Ví dụ |
| :--- | :--- | :--- |
| `CSV_PATH` | Đường dẫn tới file CSV dữ liệu | `None` (dùng dữ liệu mẫu) hoặc `"data/titanic.csv"` |
| `TARGET_COL` | Tên cột mục tiêu cần dự đoán | `"target"`, `"Survived"`, `"Price"`, ... |
| `PROBLEM_TYPE` | Dạng bài toán | `"classification"` hoặc `"regression"` |
| `CHOSEN_MODEL` | Mô hình đem đi tinh chỉnh ở Bước 6 | `"Linear/Logistic"`, `"Random Forest"`, `"Gradient Boosting"`, `"SVM"`, `"KNN"` |

### 2. Tùy biến Feature Engineering (Tùy chọn)

Thêm các đặc trưng mới theo nghiệp vụ bài toán bên trong hàm `custom_feature_engineering(df_input)`:

```python
def custom_feature_engineering(df_input):
    data = df_input.copy()
    # Ví dụ:
    # data["ty_le_moi"] = data["cot_A"] / (data["cot_B"] + 0.1)
    return data
```

### 3. Chạy pipeline

```bash
python ml_pipeline.py
```

### 4. Tái sử dụng mô hình đã lưu

Sau khi chạy xong, toàn bộ pipeline (bao gồm cả bước Feature Engineering và tiền xử lý) được lưu tại `best_ml_pipeline.pkl`:

```python
import joblib
import pandas as pd

model = joblib.load("best_ml_pipeline.pkl")
new_data = pd.read_csv("new_samples.csv")
predictions = model.predict(new_data)
```

---

## Yêu cầu hệ thống

- Python `>= 3.10` (yêu cầu `scikit-learn >= 1.4.0` cho hàm `root_mean_squared_error`)
- Các thư viện được liệt kê chi tiết trong [`requirements.txt`](requirements.txt)
