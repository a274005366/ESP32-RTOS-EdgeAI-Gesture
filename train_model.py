
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# 1. 基本設定
# =========================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]

LABELS = [
    "Idle",
    "Vertical",
    "Horizontal",
    "Circle",
    "Unknown"
]

SAMPLES = 100

# =========================
# 2. 讀取資料
# =========================

files = sorted(DATASET.glob("gesture_*.csv"))

if not files:
    raise SystemExit("找不到 CSV 資料")

df = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

print("=" * 40)
print("V0.4 AI Model Training")
print("=" * 40)
print("CSV files:", len(files))
print("Total rows:", len(df))
print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())

# =========================
# 3. 特徵提取
# =========================

def extract_features(data):
    features = []

    for axis in range(6):
        x = data[:, axis]

        features.extend([
            np.mean(x),
            np.std(x),
            np.min(x),
            np.max(x),
            np.max(x) - np.min(x),
            np.sqrt(np.mean(x ** 2))
        ])

    return features


feature_names = [
    f"{axis}_{stat}"
    for axis in AXES
    for stat in [
        "mean", "std", "min",
        "max", "range", "rms"
    ]
]

X = []
y = []
skipped = 0

groups = df.groupby(
    ["session", "label", "trial"]
)

for (session, label, trial), group in groups:

    group = group.sort_values("timestamp")

    if len(group) != SAMPLES:
        skipped += 1
        continue

    data = group[AXES].to_numpy(dtype=float)
    dt = np.diff(group["timestamp"].to_numpy())

    if not np.isfinite(data).all():
        skipped += 1
        continue

    if not np.all((dt >= 15) & (dt <= 25)):
        skipped += 1
        continue

    if label not in range(5):
        skipped += 1
        continue

    X.append(extract_features(data))
    y.append(int(label))

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("\nValid gesture samples:", len(X))
print("Skipped samples:", skipped)

if len(X) == 0 or len(np.unique(y)) != 5:
    raise SystemExit("有效手勢資料不足")

print("Features per sample:", X.shape[1])

# =========================
# 4. 切分訓練與測試資料
# =========================

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# =========================
# 5. Random Forest AI 訓練
# =========================

print("\nTraining AI model...")

model = RandomForestClassifier(
    n_estimators=30,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")

# =========================
# 6. 模型測試
# =========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test, y_pred
)

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(5)),
    target_names=LABELS,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(5))
)

print("\n" + "=" * 40)
print(f"Accuracy: {accuracy * 100:.2f}%")
print("=" * 40)
print(report)
print("Confusion Matrix:")
print(cm)

# =========================
# 7. 儲存 AI 模型
# =========================

joblib.dump(
    model,
    MODELS / "gesture_model.pkl"
)

# =========================
# 8. 儲存測試結果
# =========================

with open(
    RESULTS / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    f.write(report)

metrics = {
    "accuracy": float(accuracy),
    "total_samples": int(len(X)),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "skipped_samples": skipped,
    "features": int(X.shape[1]),
    "n_estimators": 30,
    "max_depth": 5,
    "random_state": 42
}

with open(
    RESULTS / "metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

# =========================
# 9. 繪製混淆矩陣
# =========================

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABELS,
    yticklabels=LABELS
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title(
    f"Gesture Confusion Matrix\n"
    f"Accuracy: {accuracy * 100:.2f}%"
)

plt.tight_layout()

plt.savefig(
    RESULTS / "confusion_matrix.png",
    dpi=300
)

plt.close()

# =========================
# 10. 特徵重要性分析
# =========================

importance = pd.Series(
    model.feature_importances_,
    index=feature_names
).sort_values(ascending=False)

importance.to_csv(
    RESULTS / "feature_importance.csv",
    header=["importance"]
)

plt.figure(figsize=(10, 7))

importance.head(15).sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.xlabel("Importance")
plt.title("Top 15 Feature Importance")
plt.tight_layout()

plt.savefig(
    RESULTS / "feature_importance.png",
    dpi=300
)

plt.close()

print("\n" + "=" * 40)
print("All tasks completed!")
print("Model saved:", MODELS)
print("Results saved:", RESULTS)
print("=" * 40)
