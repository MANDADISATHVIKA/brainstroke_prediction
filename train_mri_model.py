import cv2
import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# =====================================================
# DATASET PATH  (MUST EXIST)
# =====================================================
DATASET_DIR = r"C:\Users\HP\Desktop\major project\dataset_image\dataset 2"
# Folder structure:
# dataset 2/
# ├── no/     (No Stroke)
# └── yes/    (Stroke)

# =====================================================
# PROJECT PATHS
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================================
# HOG FEATURE EXTRACTION FUNCTION
# =====================================================
def extract_hog(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not readable")

    img = cv2.resize(img, (128, 128))
    hog = cv2.HOGDescriptor()
    features = hog.compute(img)
    return features.flatten()

# =====================================================
# LOAD DATASET
# =====================================================
X = []
y = []

class_names = ["no", "yes"]  # 0 = No Stroke, 1 = Stroke

for label, folder in enumerate(class_names):
    folder_path = os.path.join(DATASET_DIR, folder)

    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        continue

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(folder_path, filename)

        try:
            features = extract_hog(img_path)
            X.append(features)
            y.append(label)
        except Exception:
            print("⚠️ Skipping corrupted image:", img_path)

X = np.array(X)
y = np.array(y)

print(f"Total images loaded: {len(X)}")
print(f"   No Stroke: {np.sum(y == 0)}")
print(f"   Stroke: {np.sum(y == 1)}")

# =====================================================
# BALANCED SUBSET SELECTION (IMPORTANT)
# =====================================================
no_idx = np.where(y == 0)[0]
yes_idx = np.where(y == 1)[0]

n_samples = min(500, len(no_idx), len(yes_idx))

selected_idx = np.concatenate([
    no_idx[:n_samples],
    yes_idx[:n_samples]
])

X = X[selected_idx]
y = y[selected_idx]

print(f"Using balanced subset: {n_samples} No + {n_samples} Stroke")

# =====================================================
# TRAIN-TEST SPLIT
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# SVM PIPELINE (SCALER + LINEAR SVM)
# =====================================================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="linear",
        probability=True,
        max_iter=2000
    ))
])

print(" Training MRI SVM model... (please wait)")
pipeline.fit(X_train, y_train)
print("Training completed")

# =====================================================
# SAVE MODEL
# =====================================================
model_path = os.path.join(MODEL_DIR, "mri_svm.pkl")
joblib.dump(pipeline, model_path)

print(" MRI SVM model trained and saved successfully")
print(" Model location:", model_path)
