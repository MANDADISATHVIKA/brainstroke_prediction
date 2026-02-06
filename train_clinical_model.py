import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ================= LOAD DATA =================
data = pd.read_csv(
    r"C:\Users\HP\Desktop\major project\datasets_excel\excel dataset 1\healthcare-dataset-stroke-data.csv"
)

# ================= BASIC CLEANING =================
# Drop ID column if present
if "id" in data.columns:
    data = data.drop(columns=["id"])

# Remove rare gender category
data = data[data["gender"].isin(["Male", "Female"])]

# ================= HANDLE MISSING VALUES =================
data["bmi"] = data["bmi"].fillna(data["bmi"].mean())
data["smoking_status"] = data["smoking_status"].fillna("never smoked")

# ================= ENCODE CATEGORICAL =================
data["gender"] = data["gender"].map({"Male": 1, "Female": 0})
data["ever_married"] = data["ever_married"].map({"Yes": 1, "No": 0})
data["Residence_type"] = data["Residence_type"].map({"Urban": 1, "Rural": 0})

data["work_type"] = data["work_type"].map({
    "Private": 0,
    "Self-employed": 1,
    "Govt_job": 2,
    "children": 3,
    "Never_worked": 4
})

data["smoking_status"] = data["smoking_status"].map({
    "never smoked": 0,
    "formerly smoked": 1,
    "smokes": 2
})

# ================= FINAL NaN CHECK =================
data = data.dropna()   # VERY IMPORTANT

# ================= FEATURES & TARGET =================
X = data[
    [
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "avg_glucose_level",
        "bmi",
        "smoking_status",
    ]
]
y = data["stroke"]

print("Dataset size after cleaning:", X.shape)
print("Stroke cases:", y.sum())

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ================= MODEL =================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced"
    ))
])

# ================= TRAIN =================
pipeline.fit(X_train, y_train)

# ================= SAVE =================
joblib.dump(pipeline, "models/clinical_svm.pkl")

print("Clinical SVM retrained successfully with class balancing")
