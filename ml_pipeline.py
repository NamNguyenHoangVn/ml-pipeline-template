# ==============================================================================
# PHẦN 0: IMPORT TOÀN BỘ THƯ VIỆN CẦN THIẾT CHO MỌI BÀI TOÁN ML
# ==============================================================================
import math
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

# Thuật toán cho bài toán PHÂN LOẠI (Classification)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# Thuật toán cho bài toán HỒI QUY (Regression)
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

# Thước đo đánh giá cho cả 2 dạng bài toán
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    root_mean_squared_error, mean_absolute_error, r2_score
)


# ==============================================================================
# KHU VỰC CẤU HÌNH CHUNG (MỖI KHI LÀM BÀI MỚI CHỈ CẦN SỬA ĐÚNG 4 DÒNG NÀY)
# ==============================================================================
# 1. Đường dẫn file CSV của em (Để None nếu muốn chạy thử dữ liệu mẫu có sẵn bên dưới)
CSV_PATH = None                 # Ví dụ khi dùng file thật: "data/titanic.csv"

# 2. Tên cột đáp án cần dự đoán
TARGET_COL = "target"           # Ví dụ: "Survived", "Price", "duoc_duyet"

# 3. Chọn dạng bài toán:
# - Gõ "classification" nếu cột đáp án là nhóm/nhãn (0/1, Có/Không, A/B/C)
# - Gõ "regression"     nếu cột đáp án là số liên tục (giá nhà, doanh thu, nhiệt độ)
PROBLEM_TYPE = "classification"

# 4. Tên mô hình em muốn đem đi tinh chỉnh ở Bước 6:
# (Chọn 1 trong 5 tên: "Linear/Logistic", "Random Forest", "Gradient Boosting", "SVM", "KNN")
CHOSEN_MODEL = "Random Forest"


# ==============================================================================
# BƯỚC 1: NẠP DỮ LIỆU & LÀM SẠCH CƠ BẢN
# ==============================================================================
if CSV_PATH is not None:
    df = pd.read_csv(CSV_PATH)
else:
    # Tạo sẵn dữ liệu giả lập để em bấm chạy thử bộ khung này ngay lập tức
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "chi_so_1": np.round(rng.normal(50, 15, 600), 1),
        "chi_so_2": np.round(rng.exponential(30, 600), 1),
        "chi_so_3": rng.integers(1, 10, 600).astype(float),
        "nhom_loai": rng.choice(["Loai_A", "Loai_B", "Loai_C"], 600),
        "target": rng.choice([0, 1], 600, p=[0.65, 0.35]) if PROBLEM_TYPE == "classification"
                  else np.round(rng.uniform(10, 100, 600), 2)
    })

# Xóa các dòng bị trùng lặp hoàn toàn
df = df.drop_duplicates()

# Xóa các dòng bị khuyết ngay tại cột đáp án (không có đáp án thì không thể dạy máy)
df = df.dropna(subset=[TARGET_COL])


# ==============================================================================
# BƯỚC 2: KHÁM PHÁ DỮ LIỆU & TRỰC QUAN HÓA (EDA TỰ ĐỘNG THEO DẠNG BÀI)
# ==============================================================================
print("================ BƯỚC 2: KHÁM PHÁ DỮ LIỆU (EDA) ================")
print("Kích thước bảng dữ liệu (Số dòng, Số cột):", df.shape)
print("\nSố lượng ô trống (NaN) ở từng cột:\n", df.isnull().sum())
print("\nThống kê mô tả các cột số:\n", df.describe().round(2))

# Vẽ 2 biểu đồ cơ bản: Phân phối cột mục tiêu y & Ma trận tương quan giữa các cột số
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

if PROBLEM_TYPE == "classification":
    print("\nTỷ lệ các nhóm nhãn mục tiêu:\n", df[TARGET_COL].value_counts(normalize=True).round(3))
    sns.countplot(x=TARGET_COL, data=df, ax=axes[0]).set_title("Tỷ lệ các nhãn mục tiêu (y)")
else:
    sns.histplot(df[TARGET_COL], kde=True, ax=axes[0]).set_title("Phân phối giá trị mục tiêu (y)")

num_df = df.select_dtypes(include=["int64", "float64"])
if num_df.shape[1] >= 2:
    sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=axes[1]).set_title("Tương quan cột số")

plt.tight_layout()
plt.show()

# Tách bảng đặc trưng đầu vào X và cột đáp án y
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]


# ==============================================================================
# BƯỚC 3: CHIA TẬP TRAIN (80%) VÀ TẬP TEST (20%)
# ==============================================================================
# Tự động bật stratify=y nếu là Phân loại, và tắt đi nếu là Hồi quy
stratify_param = y if PROBLEM_TYPE == "classification" else None

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=stratify_param, random_state=42
)


# ==============================================================================
# BƯỚC 4: FEATURE ENGINEERING & TIỀN XỬ LÝ TỰ ĐỘNG
# ==============================================================================
# --- NƠI EM VIẾT THÊM CÁC CỘT ĐẶC TRƯNG MỚI CHO TỪNG BÀI ---
def custom_feature_engineering(df_input):
    data = df_input.copy()
    # Ví dụ cách thêm cột mới khi làm bài thật (bỏ dấu # và sửa theo tên cột bài của em):
    # data["ty_le_moi"] = data["cot_A"] / (data["cot_B"] + 0.1)
    # data["tong_cong"] = data["cot_A"] + data["cot_B"]
    return data

feature_step = FunctionTransformer(custom_feature_engineering)

# Tự động chạy thử hàm Feature trên 5 dòng đầu để lấy danh sách cột số & cột chữ mới nhất
X_sample_after_fe = feature_step.fit_transform(X_train.head(5))
num_cols = X_sample_after_fe.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X_sample_after_fe.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

# Dây chuyền làm sạch cột số: Điền ô trống bằng trung vị -> Chuẩn hóa thang đo
num_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Dây chuyền làm sạch cột chữ: Điền ô trống bằng chữ phổ biến nhất -> Mã hóa One-Hot
cat_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Bộ điều phối tổng hợp cho cả 2 loại cột
preprocessor = ColumnTransformer(transformers=[
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])


# ==============================================================================
# BƯỚC 5: ĐUA NGỰA MÔ HÌNH GỐC & LẤY ĐIỂM MỐC BASELINE BẰNG K-FOLD
# ==============================================================================
print("\n================ BƯỚC 5: XẾP HẠNG MÔ HÌNH MẶC ĐỊNH (5-FOLD CV) ================")

# Tự động nạp bộ thuật toán và thước đo tương ứng với PROBLEM_TYPE
if PROBLEM_TYPE == "classification":
    # Dùng "f1_weighted" để chạy mượt cho cả bài 2 nhãn (0/1) lẫn bài nhiều nhãn (A/B/C)
    SCORING_METRIC = "f1_weighted"
    MODELS_DICT = {
        "Linear/Logistic":   LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":     RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "SVM":               SVC(random_state=42),
        "KNN":               KNeighborsClassifier()
    }
else:
    SCORING_METRIC = "r2"
    MODELS_DICT = {
        "Linear/Logistic":   Ridge(random_state=42),
        "Random Forest":     RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "SVM":               SVR(),
        "KNN":               KNeighborsRegressor()
    }

# Vòng lặp chấm điểm 5-Fold cho tất cả các thuật toán mặc định
for name, model in MODELS_DICT.items():
    temp_pipe = Pipeline(steps=[("feat", feature_step), ("prep", preprocessor), ("model", model)])
    scores = cross_val_score(temp_pipe, X_train, y_train, cv=5, scoring=SCORING_METRIC, n_jobs=-1)
    print(f"{name:20s} | Mean {SCORING_METRIC.upper()}: {scores.mean():.4f} (+/- {scores.std():.4f})")

# Đóng gói riêng mô hình em đã chọn ở CHOSEN_MODEL để đem đi kiểm tra học vẹt và tinh chỉnh
baseline_pipe = Pipeline(steps=[
    ("feat", feature_step),
    ("prep", preprocessor),
    ("model", MODELS_DICT[CHOSEN_MODEL])
])

baseline_cv_score = cross_val_score(baseline_pipe, X_train, y_train, cv=5, scoring=SCORING_METRIC, n_jobs=-1).mean()
baseline_pipe.fit(X_train, y_train)
baseline_train_score = baseline_pipe.score(X_train, y_train)

print(f"\n--> Đã chọn [{CHOSEN_MODEL}] để tinh chỉnh.")
print(f"--> Điểm Mốc K-Fold (Baseline): {baseline_cv_score:.4f}")
print(f"--> Điểm làm lại tập Train:      {baseline_train_score:.4f} (Kiểm tra học vẹt)\n")


# ==============================================================================
# BƯỚC 6: TINH CHỈNH HYPERPARAMETERS TỰ ĐỘNG & CHỐT CHẶN AN TOÀN
# ==============================================================================
print(f"================ BƯỚC 6: TINH CHỈNH [{CHOSEN_MODEL}] ================")
N = len(X_train)
auto_leaf = sorted(list(set([1, max(1, int(N * 0.005)), max(1, int(N * 0.01)), max(1, int(N * 0.02)), max(1, int(N * 0.05))])))

# Kho dải tham số tự động khớp với từng thuật toán
PARAM_GRIDS = {
    "Linear/Logistic":   {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0]} if PROBLEM_TYPE == "classification"
                         else {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "Random Forest":     {"model__n_estimators": [100, 200, 300], "model__max_depth": [4, 8, 12, 16, None], "model__min_samples_leaf": auto_leaf},
    "Gradient Boosting": {"model__n_estimators": [100, 200, 300], "model__learning_rate": [0.01, 0.05, 0.1], "model__max_depth": [2, 3, 5], "model__min_samples_leaf": auto_leaf},
    "SVM":               {"model__C": [0.1, 1.0, 10.0, 50.0], "model__gamma": ["scale", "auto", 0.01, 0.1]},
    "KNN":               {"model__n_neighbors": [3, 5, 7, 11, 15, 21], "model__weights": ["uniform", "distance"]}
}

selected_grid = PARAM_GRIDS[CHOSEN_MODEL]
total_combos = math.prod(len(v) for v in selected_grid.values())

# Tự động dùng GridSearchCV nếu ít tổ hợp, hoặc RandomizedSearchCV nếu nhiều tổ hợp
if total_combos <= 25:
    tuner = GridSearchCV(baseline_pipe, selected_grid, cv=5, scoring=SCORING_METRIC, refit=True, n_jobs=-1)
else:
    tuner = RandomizedSearchCV(baseline_pipe, selected_grid, n_iter=25, cv=5, scoring=SCORING_METRIC, refit=True, n_jobs=-1, random_state=42)

tuner.fit(X_train, y_train)
print("Bộ tham số tốt nhất:", tuner.best_params_)
print(f"Điểm K-Fold sau Tuning: {tuner.best_score_:.4f} (So với mốc gốc: {baseline_cv_score:.4f})")

# Chốt chặn an toàn: Chỉ dùng bản Tuning nếu điểm K-Fold thực sự cao hơn bản gốc
if tuner.best_score_ > baseline_cv_score:
    print("--> Chốt dùng mô hình đã Tuning!\n")
    final_model = tuner.best_estimator_
else:
    print("--> Giữ lại mô hình Baseline gốc (do Tuning không vượt qua mốc)!\n")
    final_model = baseline_pipe


# ==============================================================================
# BƯỚC 7: ĐÁNH GIÁ TẬP TEST, XEM YẾU TỐ QUAN TRỌNG & XUẤT FILE MÔ HÌNH
# ==============================================================================
print("================ BƯỚC 7: KẾT QUẢ THI THẬT TRÊN TẬP TEST ================")
y_pred = final_model.predict(X_test)

if PROBLEM_TYPE == "classification":
    print(f"Test F1-Score (Weighted): {f1_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"Test Accuracy:            {accuracy_score(y_test, y_pred):.4f}\n")
    print("Báo cáo chi tiết:\n", classification_report(y_test, y_pred))
    print("Ma trận nhầm lẫn (Confusion Matrix):\n", confusion_matrix(y_test, y_pred))
else:
    print(f"Test MAE (Sai số tuyệt đối TB): {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"Test RMSE (Sai số bình phương): {root_mean_squared_error(y_test, y_pred):.4f}")
    print(f"Test R2 Score:                  {r2_score(y_test, y_pred):.4f}")

# Trích xuất Top 10 yếu tố quan trọng nhất (nếu mô hình hỗ trợ)
model_step = final_model.named_steps["model"]
feature_names = final_model.named_steps["prep"].get_feature_names_out()

if hasattr(model_step, "feature_importances_"):
    importances = model_step.feature_importances_
elif hasattr(model_step, "coef_"):
    importances = np.abs(model_step.coef_).mean(axis=0) if model_step.coef_.ndim > 1 else np.abs(model_step.coef_)
else:
    importances = None

if importances is not None:
    imp_df = pd.DataFrame({"Dac_trung": feature_names, "Do_quan_trong": importances}).sort_values(by="Do_quan_trong", ascending=False)
    print("\nTop 10 yếu tố ảnh hưởng mạnh nhất tới dự đoán:\n", imp_df.head(10))

# Lưu toàn bộ Pipeline hoàn chỉnh thành file .pkl
joblib.dump(final_model, "best_ml_pipeline.pkl")
print("\nĐã lưu mô hình hoàn chỉnh thành công vào file: best_ml_pipeline.pkl")
