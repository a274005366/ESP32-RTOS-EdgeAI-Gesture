
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)

# ==========================================
# V0.11.0
# Fast Window Edge AI Optimization
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET_DIR = ROOT / "dataset"

MODEL_DIR = ROOT / "models" / "fast_models"

RESULT_DIR = ROOT / "results" / "fast_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

SAMPLE_INTERVAL_MS = 20

ORIGINAL_WINDOW = 100

WINDOW_SIZES = [100, 50, 30, 25, 20]

# Slide 5 samples = 100 ms.
STRIDE = 5

N_ESTIMATORS = 20

MAX_DEPTH = 10

MIN_SAMPLES_LEAF = 2

TEST_SIZE = 0.2

VALIDATION_SIZE = 0.2

CONFIDENCE_THRESHOLD = 0.50

AXES = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

LABELS = [
    "Idle",
    "Vertical",
    "Horizontal",
    "Circle",
    "Unknown"
]

GAME_LABELS = [1, 2, 3]

CORRELATION_PAIRS = [
    (0, 1),
    (0, 2),
    (1, 2),
    (3, 4),
    (3, 5),
    (4, 5),
    (0, 3),
    (1, 4),
    (2, 5)
]

# ==========================================
# Label normalization
# ==========================================

def normalize_label(value):

    text = str(value).strip().lower()

    mapping = {
        "idle": 0,
        "vertical": 1,
        "horizontal": 2,
        "circle": 3,
        "unknown": 4
    }

    if text in mapping:
        return mapping[text]

    try:

        number = float(text)

        if number.is_integer():

            number = int(number)

            if 0 <= number <= 4:
                return number

    except ValueError:
        pass

    raise ValueError(
        f"Invalid label: {value}"
    )


# ==========================================
# Load original dataset
# ==========================================

def load_dataset():

    files = sorted(
        DATASET_DIR.glob("gesture_*.csv")
    )

    if not files:

        raise FileNotFoundError(
            f"No gesture CSV found: {DATASET_DIR}"
        )

    frames = []

    for file in files:

        df = pd.read_csv(file)

        df.columns = [
            str(c).strip().lower()
            for c in df.columns
        ]

        required = AXES + [
            "label",
            "trial"
        ]

        missing = [
            c for c in required
            if c not in df.columns
        ]

        if missing:

            raise ValueError(
                f"{file.name}: missing {missing}"
            )

        if "session" not in df.columns:

            df["session"] = file.stem

        df["label"] = df["label"].apply(
            normalize_label
        )

        timestamp_candidates = [
            "timestamp_ms",
            "timestamp",
            "time_ms",
            "t_ms",
            "millis"
        ]

        timestamp_column = next(
            (
                c for c in timestamp_candidates
                if c in df.columns
            ),
            None
        )

        if timestamp_column is None:

            raise ValueError(
                f"{file.name}: timestamp column not found"
            )

        df["_timestamp"] = pd.to_numeric(
            df[timestamp_column],
            errors="coerce"
        )

        frames.append(df)

        print(
            f"Loaded {file.name}: "
            f"{len(df)} rows"
        )

    data = pd.concat(
        frames,
        ignore_index=True
    )

    trials = []
    labels = []
    trial_ids = []

    rejected = 0

    grouped = data.groupby(
        ["session", "label", "trial"],
        sort=True
    )

    for key, group in grouped:

        group = group.sort_values(
            "_timestamp"
        )

        if len(group) != ORIGINAL_WINDOW:

            rejected += 1
            continue

        values = group[AXES].apply(
            pd.to_numeric,
            errors="coerce"
        ).to_numpy(dtype=np.float64)

        timestamps = group[
            "_timestamp"
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():

            rejected += 1
            continue

        if not np.isfinite(timestamps).all():

            rejected += 1
            continue

        dt = np.diff(timestamps)

        if np.any(dt < 15) or np.any(dt > 25):

            rejected += 1
            continue

        trials.append(values)

        labels.append(int(key[1]))

        trial_ids.append(
            "|".join(map(str, key))
        )

    if not trials:

        raise RuntimeError(
            "No valid trials. Check CSV columns "
            "and timestamp units."
        )

    X = np.asarray(
        trials,
        dtype=np.float64
    )

    y = np.asarray(
        labels,
        dtype=np.int32
    )

    print()
    print("=" * 60)
    print("Valid trials:", len(X))
    print("Rejected trials:", rejected)
    print("Dataset shape:", X.shape)

    for i, name in enumerate(LABELS):

        print(
            f"{name:12s}: "
            f"{np.sum(y == i)} trials"
        )

    print("=" * 60)

    return X, y, trial_ids


# ==========================================
# 81 feature extraction
# ==========================================

def extract_features(window):

    window = np.asarray(
        window,
        dtype=np.float64
    )

    features = []

    n = len(window)

    half = n // 2

    # --------------------------------------
    # 36 basic features
    # --------------------------------------

    for axis in range(6):

        x = window[:, axis]

        minimum = np.min(x)
        maximum = np.max(x)

        features.extend([
            np.mean(x),
            np.std(x),
            minimum,
            maximum,
            maximum - minimum,
            np.sqrt(np.mean(x * x))
        ])

    # --------------------------------------
    # 30 temporal features
    # --------------------------------------

    for axis in range(6):

        x = window[:, axis]

        diff = np.diff(x)

        first_mean = np.mean(
            x[:half]
        )

        last_mean = np.mean(
            x[half:]
        )

        features.extend([
            np.mean(np.abs(diff)),
            np.std(diff),
            first_mean,
            last_mean,
            last_mean - first_mean
        ])

    # --------------------------------------
    # 6 magnitude features
    # --------------------------------------

    acc_mag = np.sqrt(
        np.sum(
            window[:, :3] ** 2,
            axis=1
        )
    )

    gyro_mag = np.sqrt(
        np.sum(
            window[:, 3:] ** 2,
            axis=1
        )
    )

    for magnitude in [
        acc_mag,
        gyro_mag
    ]:

        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
            np.max(magnitude)
        ])

    # --------------------------------------
    # 9 correlation features
    # --------------------------------------

    for a, b in CORRELATION_PAIRS:

        x = window[:, a]
        y = window[:, b]

        if (
            np.std(x) < 1e-8
            or np.std(y) < 1e-8
        ):

            corr = 0.0

        else:

            corr = np.corrcoef(
                x, y
            )[0, 1]

        features.append(corr)

    features = np.asarray(
        features,
        dtype=np.float32
    )

    if len(features) != 81:

        raise RuntimeError(
            f"Invalid feature count: {len(features)}"
        )

    if not np.isfinite(features).all():

        raise RuntimeError(
            "Non-finite feature detected"
        )

    return features


# ==========================================
# Create sliding windows
# ==========================================

def build_windows(
    trials,
    labels,
    window_size
):

    features = []
    targets = []

    for trial, label in zip(
        trials,
        labels
    ):

        last_start = (
            len(trial) - window_size
        )

        for start in range(
            0,
            last_start + 1,
            STRIDE
        ):

            window = trial[
                start:start + window_size
            ]

            features.append(
                extract_features(window)
            )

            targets.append(label)

    return (
        np.asarray(
            features,
            dtype=np.float32
        ),
        np.asarray(
            targets,
            dtype=np.int32
        )
    )


# ==========================================
# Confidence filtering
# ==========================================

def predict_filtered(model, features):

    probabilities = model.predict_proba(
        features
    )

    best_index = np.argmax(
        probabilities,
        axis=1
    )

    predictions = model.classes_[
        best_index
    ].copy()

    confidence = np.max(
        probabilities,
        axis=1
    )

    predictions[
        confidence < CONFIDENCE_THRESHOLD
    ] = 4

    return predictions, confidence


# ==========================================
# Simulated gesture transitions
# ==========================================

def evaluate_transitions(
    model,
    trials,
    labels,
    window_size
):

    records = []

    # Only game gestures.
    # Vertical / Horizontal / Circle.

    for i, first in enumerate(trials):

        first_label = int(labels[i])

        if first_label not in GAME_LABELS:
            continue

        for j, second in enumerate(trials):

            second_label = int(labels[j])

            if second_label not in GAME_LABELS:
                continue

            if first_label == second_label:
                continue

            # Artificial transition:
            # first gesture -> second gesture.

            stream = np.concatenate(
                [first, second],
                axis=0
            )

            boundary = len(first)

            windows = []
            times = []

            for end in range(
                boundary + STRIDE,
                len(stream) + 1,
                STRIDE
            ):

                window = stream[
                    end - window_size:end
                ]

                windows.append(
                    extract_features(window)
                )

                times.append(
                    (end - boundary)
                    * SAMPLE_INTERVAL_MS
                )

            predictions, confidence = (
                predict_filtered(
                    model,
                    np.asarray(windows)
                )
            )

            first_correct_ms = None

            stable_correct_ms = None

            stable_count = 0

            for k, prediction in enumerate(
                predictions
            ):

                if prediction == second_label:

                    if first_correct_ms is None:

                        first_correct_ms = times[k]

                    stable_count += 1

                    if stable_count >= 2:

                        stable_correct_ms = times[k]

                        break

                else:

                    stable_count = 0

            records.append({
                "from": LABELS[first_label],
                "to": LABELS[second_label],
                "first_correct_ms": first_correct_ms,
                "stable_correct_ms": stable_correct_ms,
                "success": (
                    stable_correct_ms is not None
                ),
                "unknown_rate": float(
                    np.mean(predictions == 4)
                ),
                "mean_confidence": float(
                    np.mean(confidence)
                )
            })

    df = pd.DataFrame(records)

    if df.empty:

        raise RuntimeError(
            "No transition pairs available"
        )

    successful = df[
        df["success"]
    ]

    if len(successful):

        median_ms = float(
            successful[
                "stable_correct_ms"
            ].median()
        )

        p95_ms = float(
            successful[
                "stable_correct_ms"
            ].quantile(0.95)
        )

    else:

        median_ms = None
        p95_ms = None

    summary = {
        "transition_pairs": len(df),
        "transition_success_rate": float(
            df["success"].mean()
        ),
        "transition_median_ms": median_ms,
        "transition_p95_ms": p95_ms,
        "transition_unknown_rate": float(
            df["unknown_rate"].mean()
        )
    }

    return summary, df


# ==========================================
# Save confusion matrix
# ==========================================

def save_confusion_matrix(
    y_true,
    y_pred,
    window_size,
    name
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(5))
    )

    plt.figure(
        figsize=(8, 6)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS
    )

    plt.xlabel("Predicted gesture")
    plt.ylabel("Actual gesture")

    plt.title(
        f"W{window_size} - {name}"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR
        / f"W{window_size}_{name}_cm.png",
        dpi=180
    )

    plt.close()

    return matrix.tolist()


# ==========================================
# Evaluate model
# ==========================================

def evaluate_model(
    model,
    trials,
    labels,
    window_size,
    split_name
):

    X, y = build_windows(
        trials,
        labels,
        window_size
    )

    raw = model.predict(X)

    predictions, confidence = (
        predict_filtered(model, X)
    )

    game_mask = np.isin(
        y,
        GAME_LABELS
    )

    idle_mask = y == 0

    unknown_mask = y == 4

    per_class = {}

    for i, name in enumerate(LABELS):

        mask = y == i

        per_class[name] = float(
            np.mean(
                predictions[mask] == i
            )
        )

    transition_summary, transition_df = (
        evaluate_transitions(
            model,
            trials,
            labels,
            window_size
        )
    )

    transition_df.to_csv(
        RESULT_DIR
        / f"W{window_size}_{split_name}_transitions.csv",
        index=False
    )

    matrix = save_confusion_matrix(
        y,
        predictions,
        window_size,
        split_name
    )

    metrics = {
        "samples": len(y),
        "raw_accuracy": float(
            accuracy_score(y, raw)
        ),
        "accuracy": float(
            accuracy_score(
                y,
                predictions
            )
        ),
        "macro_f1": float(
            f1_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "game_accuracy": float(
            np.mean(
                predictions[game_mask]
                == y[game_mask]
            )
        ),
        "game_unknown_rate": float(
            np.mean(
                predictions[game_mask] == 4
            )
        ),
        "idle_false_trigger_rate": float(
            np.mean(
                np.isin(
                    predictions[idle_mask],
                    GAME_LABELS
                )
            )
        ),
        "unknown_false_trigger_rate": float(
            np.mean(
                np.isin(
                    predictions[unknown_mask],
                    GAME_LABELS
                )
            )
        ),
        "mean_confidence": float(
            np.mean(confidence)
        ),
        "per_class_accuracy": per_class,
        "confusion_matrix": matrix,
        "classification_report": (
            classification_report(
                y,
                predictions,
                labels=list(range(5)),
                target_names=LABELS,
                output_dict=True,
                zero_division=0
            )
        )
    }

    metrics.update(
        transition_summary
    )

    return metrics


# ==========================================
# Train one model
# ==========================================

def train_model(
    window_size,
    train_trials,
    train_labels
):

    X_train, y_train = build_windows(
        train_trials,
        train_labels,
        window_size
    )

    print(
        "Training windows:",
        len(X_train)
    )

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_seconds = (
        time.perf_counter() - start
    )

    nodes = sum(
        tree.tree_.node_count
        for tree in model.estimators_
    )

    model_path = (
        MODEL_DIR
        / f"gesture_model_W{window_size}.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    metadata = {
        "window_size": window_size,
        "window_ms": (
            window_size
            * SAMPLE_INTERVAL_MS
        ),
        "sample_interval_ms": SAMPLE_INTERVAL_MS,
        "stride": STRIDE,
        "features": 81,
        "trees": N_ESTIMATORS,
        "nodes": int(nodes),
        "training_windows": len(X_train),
        "training_seconds": training_seconds,
        "pkl_size_bytes": (
            model_path.stat().st_size
        ),
        "model_path": str(model_path)
    }

    return model, metadata


# ==========================================
# Candidate selection
# ==========================================

def selection_score(metrics):

    # Selection uses validation data only.
    #
    # Prefer:
    # - correct game gestures
    # - successful transitions
    # - lower transition latency
    # - fewer false triggers

    game_accuracy = metrics[
        "game_accuracy"
    ]

    success_rate = metrics[
        "transition_success_rate"
    ]

    latency = metrics[
        "transition_median_ms"
    ]

    if latency is None:
        latency = 2000.0

    speed_score = max(
        0.0,
        1.0 - latency / 2000.0
    )

    false_trigger = (
        metrics["idle_false_trigger_rate"]
        + metrics["unknown_false_trigger_rate"]
    ) / 2.0

    score = (
        0.45 * game_accuracy
        + 0.25 * success_rate
        + 0.20 * speed_score
        + 0.10 * (1.0 - false_trigger)
    )

    return float(score)


# ==========================================
# Comparison plots
# ==========================================

def save_comparison(df):

    ordered = df.sort_values(
        "window_ms"
    )

    names = [
        f"W{n}"
        for n in ordered["window_size"]
    ]

    x = np.arange(len(names))

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - 0.18,
        ordered["accuracy"] * 100,
        width=0.36,
        label="Overall accuracy"
    )

    plt.bar(
        x + 0.18,
        ordered["game_accuracy"] * 100,
        width=0.36,
        label="Game gesture accuracy"
    )

    plt.xticks(x, names)
    plt.ylim(0, 105)
    plt.ylabel("Accuracy (%)")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "accuracy_comparison.png",
        dpi=180
    )

    plt.close()

    # Unknown rate.

    plt.figure(figsize=(10, 6))

    plt.bar(
        names,
        ordered["game_unknown_rate"] * 100
    )

    plt.ylabel("Unknown rate (%)")
    plt.title("Game Gestures Predicted as Unknown")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "unknown_comparison.png",
        dpi=180
    )

    plt.close()

    # Transition latency.

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - 0.18,
        ordered["transition_median_ms"],
        width=0.36,
        label="Median"
    )

    plt.bar(
        x + 0.18,
        ordered["transition_p95_ms"],
        width=0.36,
        label="P95"
    )

    plt.axhline(
        500,
        linestyle="--",
        label="500 ms target"
    )

    plt.xticks(x, names)
    plt.ylabel("Transition latency (ms)")
    plt.title("Simulated Gesture Transitions")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "transition_comparison.png",
        dpi=180
    )

    plt.close()

    # Model complexity.

    plt.figure(figsize=(10, 6))

    plt.bar(
        names,
        ordered["nodes"]
    )

    plt.ylabel("Total tree nodes")
    plt.title("Random Forest Model Complexity")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "model_complexity.png",
        dpi=180
    )

    plt.close()


# ==========================================
# Main
# ==========================================

def main():

    print()
    print("=" * 60)
    print("V0.11.0 Fast Window AI Optimization")
    print("=" * 60)

    trials, labels, trial_ids = (
        load_dataset()
    )

    indices = np.arange(
        len(trials)
    )

    # Split ORIGINAL trials first.
    # Overlapping windows never cross splits.

    development_idx, test_idx = (
        train_test_split(
            indices,
            test_size=TEST_SIZE,
            random_state=RANDOM_SEED,
            stratify=labels
        )
    )

    train_idx, val_idx = (
        train_test_split(
            development_idx,
            test_size=(
                VALIDATION_SIZE
                / (1.0 - TEST_SIZE)
            ),
            random_state=RANDOM_SEED,
            stratify=labels[
                development_idx
            ]
        )
    )

    print()
    print("Train trials:", len(train_idx))
    print("Validation trials:", len(val_idx))
    print("Test trials:", len(test_idx))

    split_info = {
        "train": [
            trial_ids[i]
            for i in train_idx
        ],
        "validation": [
            trial_ids[i]
            for i in val_idx
        ],
        "test": [
            trial_ids[i]
            for i in test_idx
        ]
    }

    with (
        RESULT_DIR / "trial_split.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            split_info,
            f,
            indent=2
        )

    rows = []
    all_metrics = {}
    models = {}

    for window_size in WINDOW_SIZES:

        print()
        print("=" * 60)

        print(
            f"Training W{window_size} "
            f"({window_size * 20} ms)"
        )

        print("=" * 60)

        model, metadata = train_model(
            window_size,
            trials[train_idx],
            labels[train_idx]
        )

        metrics = evaluate_model(
            model,
            trials[val_idx],
            labels[val_idx],
            window_size,
            "validation"
        )

        score = selection_score(
            metrics
        )

        models[window_size] = model

        result = {
            **metadata,
            **metrics,
            "selection_score": score
        }

        all_metrics[
            f"W{window_size}"
        ] = result

        rows.append({
            "window_size": window_size,
            "window_ms": metadata["window_ms"],
            "accuracy": metrics["accuracy"],
            "raw_accuracy": metrics["raw_accuracy"],
            "game_accuracy": metrics["game_accuracy"],
            "game_unknown_rate": metrics["game_unknown_rate"],
            "idle_false_trigger_rate": metrics["idle_false_trigger_rate"],
            "unknown_false_trigger_rate": metrics["unknown_false_trigger_rate"],
            "transition_success_rate": metrics["transition_success_rate"],
            "transition_median_ms": metrics["transition_median_ms"],
            "transition_p95_ms": metrics["transition_p95_ms"],
            "transition_unknown_rate": metrics["transition_unknown_rate"],
            "vertical_accuracy": metrics["per_class_accuracy"]["Vertical"],
            "horizontal_accuracy": metrics["per_class_accuracy"]["Horizontal"],
            "circle_accuracy": metrics["per_class_accuracy"]["Circle"],
            "nodes": metadata["nodes"],
            "training_seconds": metadata["training_seconds"],
            "selection_score": score
        })

        print(
            f"Accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Game accuracy: "
            f"{metrics['game_accuracy'] * 100:.2f}%"
        )

        print(
            f"Game Unknown: "
            f"{metrics['game_unknown_rate'] * 100:.2f}%"
        )

        print(
            "Transition median:",
            metrics["transition_median_ms"],
            "ms"
        )

        print(
            "Transition P95:",
            metrics["transition_p95_ms"],
            "ms"
        )

        print(
            f"Transition success: "
            f"{metrics['transition_success_rate'] * 100:.2f}%"
        )

        print("Tree nodes:", metadata["nodes"])

        print(
            f"Selection score: {score:.4f}"
        )

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(
        "selection_score",
        ascending=False
    )

    comparison.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    save_comparison(comparison)

    # Select using validation results.

    best_window = int(
        comparison.iloc[0]["window_size"]
    )

    best_model = models[best_window]

    # Evaluate the selected model on
    # the previously untouched test trials.

    print()
    print("=" * 60)
    print("FINAL TEST")
    print("=" * 60)

    final_metrics = evaluate_model(
        best_model,
        trials[test_idx],
        labels[test_idx],
        best_window,
        "test"
    )

    best_path = (
        MODEL_DIR
        / "gesture_model_fast_best.pkl"
    )

    joblib.dump(
        best_model,
        best_path
    )

    best_config = {
        "version": "V0.11.0",
        "window_size": best_window,
        "window_ms": best_window * 20,
        "sample_interval_ms": SAMPLE_INTERVAL_MS,
        "stride": STRIDE,
        "features": 81,
        "trees": N_ESTIMATORS,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "labels": LABELS,
        "model_path": str(best_path),
        "validation": all_metrics[
            f"W{best_window}"
        ],
        "test": final_metrics
    }

    with (
        RESULT_DIR / "best_model_config.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            best_config,
            f,
            indent=2
        )

    with (
        RESULT_DIR / "all_model_metrics.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_metrics,
            f,
            indent=2
        )

    print()
    print("=" * 75)
    print("MODEL COMPARISON")
    print("=" * 75)

    display = comparison[[
        "window_size",
        "window_ms",
        "accuracy",
        "game_accuracy",
        "game_unknown_rate",
        "transition_median_ms",
        "transition_success_rate",
        "selection_score"
    ]].copy()

    for column in [
        "accuracy",
        "game_accuracy",
        "game_unknown_rate",
        "transition_success_rate"
    ]:

        display[column] *= 100

    print(
        display.round(2).to_string(
            index=False
        )
    )

    print()
    print("=" * 60)
    print("BEST MODEL: W" + str(best_window))
    print("Window:", best_window * 20, "ms")

    print(
        f"Test accuracy: "
        f"{final_metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Test game accuracy: "
        f"{final_metrics['game_accuracy'] * 100:.2f}%"
    )

    print(
        f"Test game Unknown: "
        f"{final_metrics['game_unknown_rate'] * 100:.2f}%"
    )

    print(
        "Transition median:",
        final_metrics["transition_median_ms"],
        "ms"
    )

    print(
        "Transition P95:",
        final_metrics["transition_p95_ms"],
        "ms"
    )

    print()
    print("Per-class test accuracy:")

    for name, accuracy in (
        final_metrics[
            "per_class_accuracy"
        ].items()
    ):

        print(
            f"{name:12s}: "
            f"{accuracy * 100:.2f}%"
        )

    print()
    print("Best model:", best_path)
    print("Results:", RESULT_DIR)
    print("V0.11.0 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":

    main()
