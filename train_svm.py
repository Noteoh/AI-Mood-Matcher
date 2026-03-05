import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

# =========================
# LOAD DATA
# =========================
X = np.load("X_embeddings.npy")
y = np.load("y_labels.npy")

print("Data loaded:", X.shape, y.shape)

# =========================
# TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# TRAIN MODEL
# =========================
model = OneVsRestClassifier(
    LinearSVC(class_weight="balanced", max_iter=5000)
)

model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

print("F1 micro :", f1_score(y_test, y_pred, average="micro"))
print("F1 macro :", f1_score(y_test, y_pred, average="macro"))

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "emotion_svm.pkl")

print("✅ Model saved: emotion_svm.pkl")
