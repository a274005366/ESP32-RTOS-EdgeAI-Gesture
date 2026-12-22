
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# 1. Basic settings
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

start_time = time.perf_counter()

print("=" * 50)
print("V0.4.1 AI Model Optimization")
print("=" * 50)

# =========================
# 2. Load dataset
# =========================

files = sorted(DATASET.glob("gesture_*.csv"))

if not files:
    raise SystemExit("CSV files not found")

df = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

print("CSV files:", len(files))
print("Total rows:", len(df))

# =========================
# 3. Feature extraction
# =========================

def extract_features(data, enhanced=False):

    features = []

    # Original 36 features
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

    if not enhanced:
        return features

    # Additional 30 temporal features
    for axis in range(6):
        x = data[:, axis]
        dx = np.diff(x)

        features.extend([
            np.mean(np.abs(dx)),
            np.std(dx),
            np.mean(x[:50]),
            np.mean(x[50:]),
            np.mean(x[50:]) - np.mean(x[:50])
        ])

    # Additional 6 magnitude features
    acc = np.linalg.norm(data[:, :3], axis=1)
    gyro = np.linalg.norm(data[:, 3:], axis=1)

    for x in [acc, gyro]:
        features.extend([
            np.mean(x),
            np.std(x),
            np.max(x)
        ])

    # Additional 9 correlation features
    pairs = [
        (0, 1), (0, 2), (1, 2),
        (3, 4), (3, 5), (4, 5),
        (0, 3), (1, 4), (2, 5)
    ]

    for a, b in pairs:
        x = data[:, a]
        y = data[:, b]

        if np.std(x) < 1e-8 or np.std(y) < 1e-8:
            features.append(0.0)
        else:
            features.append(
                np.corrcoef(x, y)[0, 1]
            )

    return features

# =========================
# 4. Prepare gesture samples
# =========================

X_basic = []
X_enhanced = []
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

    X_basic.append(
        extract_features(data, False)
    )

    X_enhanced.append(
        extract_features(data, True)
    )

    y.append(int(label))

X_basic = np.array(X_basic, dtype=np.float32)
X_enhanced = np.array(X_enhanced, dtype=np.float32)
y = np.array(y)

print("\nValid samples:", len(y))
print("Skipped samples:", skipped)

if len(y) == 0 or len(np.unique(y)) != 5:
    raise SystemExit("Not enough valid samples")

print("Basic features:", X_basic.shape[1])
print("Enhanced features:", X_enhanced.shape[1])

# =========================
# 5. Same train/test split
# =========================

train_idx, test_idx = train_test_split(
    np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

y_train = y[train_idx]
y_test = y[test_idx]

print("Training samples:", len(train_idx))
print("Testing samples:", len(test_idx))

# =========================
# 6. Parameter search
# =========================

param_grid = {
    "n_estimators": [20, 30, 50, 80],
    "max_depth": [3, 5, 7, 9],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

datasets = {
    "basic": X_basic,
    "enhanced": X_enhanced
}

searches = {}
summary = []

for name, X in datasets.items():

    print("\n" + "=" * 50)
    print("Optimizing:", name)
    print("Features:", X.shape[1])
    print("=" * 50)

    search = GridSearchCV(
        RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ),
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
        return_train_score=False
    )

    search.fit(X[train_idx], y_train)

    searches[name] = search

    summary.append({
        "feature_set": name,
        "features": X.shape[1],
        "cv_accuracy": float(search.best_score_),
        "parameters": search.best_params_
    })

    pd.DataFrame(search.cv_results_).to_csv(
        RESULTS / f"grid_search_{name}.csv",
        index=False
    )

    print("Best parameters:", search.best_params_)
    print(
        f"CV Accuracy: {search.best_score_ * 100:.2f}%"
    )

# =========================
# 7. Select by CV accuracy
# =========================

best_name = max(
    searches,
    key=lambda name: searches[name].best_score_
)

best_search = searches[best_name]
model = best_search.best_estimator_
X = datasets[best_name]

print("\nBest feature set:", best_name)
print("Best parameters:", best_search.best_params_)

# =========================
# 8. Final test
# =========================

y_pred = model.predict(X[test_idx])

accuracy = accuracy_score(y_test, y_pred)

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

baseline_accuracy = 0.80
baseline_file = RESULTS / "metrics.json"

if baseline_file.exists():
    with open(baseline_file, encoding="utf-8") as f:
        baseline_accuracy = json.load(f)["accuracy"]

print("\n" + "=" * 50)
print("OPTIMIZATION RESULTS")
print("=" * 50)

print(f"Baseline: {baseline_accuracy * 100:.2f}%")
print(f"Optimized: {accuracy * 100:.2f}%")
print(
    f"Improvement: "
    f"{(accuracy - baseline_accuracy) * 100:+.2f} pp"
)

print("\n" + report)
print("Confusion Matrix:")
print(cm)

# =========================
# 9. Save optimized model
# =========================

joblib.dump(
    model,
    MODELS / "gesture_model_optimized.pkl"
)

total_nodes = sum(
    tree.tree_.node_count
    for tree in model.estimators_
)

metrics = {
    "baseline_accuracy": baseline_accuracy,
    "optimized_accuracy": float(accuracy),
    "cv_accuracy": float(best_search.best_score_),
    "feature_set": best_name,
    "features": int(X.shape[1]),
    "parameters": best_search.best_params_,
    "training_samples": int(len(train_idx)),
    "testing_samples": int(len(test_idx)),
    "total_tree_nodes": int(total_nodes),
    "search_summary": summary
}

with open(
    RESULTS / "optimized_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

with open(
    RESULTS / "optimized_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    f.write(report)

# =========================
# 10. Confusion matrix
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
    f"Optimized Confusion Matrix\n"
    f"Accuracy: {accuracy * 100:.2f}%"
)

plt.tight_layout()

plt.savefig(
    RESULTS / "optimized_confusion_matrix.png",
    dpi=300
)

plt.close()

# =========================
# 11. Accuracy comparison
# =========================

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Baseline", "Optimized"],
    [baseline_accuracy * 100, accuracy * 100],
    color=["gray", "steelblue"]
)

plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")
plt.title("AI Model Accuracy Comparison")

for bar in bars:
    value = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    RESULTS / "accuracy_comparison.png",
    dpi=300
)

plt.close()

# =========================
# 12. Finished
# =========================

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 50)
print("All tasks completed!")
print("Selected features:", X.shape[1])
print("Total tree nodes:", total_nodes)
print(f"Training time: {elapsed:.2f} seconds")
print("Model saved:", MODELS)
print("Results saved:", RESULTS)
print("=" * 50)
