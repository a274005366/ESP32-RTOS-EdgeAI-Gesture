
import json
from pathlib import Path

import joblib
import numpy as np

from train_fast_model import (
    load_dataset,
    build_windows
)

# ==========================================
# V0.11.1
# Export Fast Random Forest Model
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT
    / "models"
    / "fast_models"
    / "gesture_model_fast_best.pkl"
)

CONFIG_PATH = (
    ROOT
    / "results"
    / "fast_models"
    / "best_model_config.json"
)

HEADER_PATH = (
    ROOT
    / "include"
    / "gesture_model_fast.h"
)

RESULT_PATH = (
    ROOT
    / "results"
    / "fast_models"
    / "export_metrics.json"
)

LABELS = [
    "Idle",
    "Vertical",
    "Horizontal",
    "Circle",
    "Unknown"
]

# ==========================================
# Load trained model
# ==========================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not CONFIG_PATH.exists():

        raise FileNotFoundError(
            f"Config not found: {CONFIG_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    if model.n_features_in_ != 81:

        raise RuntimeError(
            "Expected 81 features"
        )

    if not np.array_equal(
        model.classes_,
        np.arange(5)
    ):

        raise RuntimeError(
            "Unexpected model classes"
        )

    return model, config


# ==========================================
# Convert Random Forest trees
# ==========================================

def convert_forest(model):

    nodes = []

    roots = []

    probabilities = []

    for estimator in model.estimators_:

        tree = estimator.tree_

        offset = len(nodes)

        roots.append(offset)

        for i in range(tree.node_count):

            left = int(
                tree.children_left[i]
            )

            right = int(
                tree.children_right[i]
            )

            is_leaf = left == -1

            if is_leaf:

                values = np.asarray(
                    tree.value[i][0],
                    dtype=np.float64
                )

                total = np.sum(values)

                if total <= 0:

                    raise RuntimeError(
                        "Invalid leaf probability"
                    )

                values = values / total

                leaf_index = len(
                    probabilities
                )

                probabilities.append(
                    values.tolist()
                )

                nodes.append({
                    "feature": -1,
                    "threshold": 0.0,
                    "left": -1,
                    "right": -1,
                    "leaf": leaf_index
                })

            else:

                nodes.append({
                    "feature": int(
                        tree.feature[i]
                    ),
                    "threshold": float(
                        tree.threshold[i]
                    ),
                    "left": offset + left,
                    "right": offset + right,
                    "leaf": -1
                })

    return nodes, roots, probabilities


# ==========================================
# Manual forest inference
# ==========================================

def predict_manual(
    features,
    nodes,
    roots,
    probabilities
):

    features = np.asarray(
        features,
        dtype=np.float32
    )

    votes = np.zeros(
        5,
        dtype=np.float64
    )

    for root in roots:

        index = root

        while True:

            node = nodes[index]

            feature = node["feature"]

            if feature < 0:

                votes += probabilities[
                    node["leaf"]
                ]

                break

            value = float(
                features[feature]
            )

            if value <= node["threshold"]:

                index = node["left"]

            else:

                index = node["right"]

    votes /= len(roots)

    prediction = int(
        np.argmax(votes)
    )

    return prediction, votes


# ==========================================
# Verify converted model
# ==========================================

def verify_model(
    model,
    config,
    nodes,
    roots,
    probabilities
):

    print()
    print("Loading verification dataset...")

    trials, labels, _ = load_dataset()

    window_size = int(
        config["window_size"]
    )

    X, _ = build_windows(
        trials,
        labels,
        window_size
    )

    expected_predictions = (
        model.predict(X)
    )

    expected_probabilities = (
        model.predict_proba(X)
    )

    actual_predictions = []

    actual_probabilities = []

    for features in X:

        prediction, probability = (
            predict_manual(
                features,
                nodes,
                roots,
                probabilities
            )
        )

        actual_predictions.append(
            prediction
        )

        actual_probabilities.append(
            probability
        )

    actual_predictions = np.asarray(
        actual_predictions
    )

    actual_probabilities = np.asarray(
        actual_probabilities
    )

    matched = int(
        np.sum(
            actual_predictions
            == expected_predictions
        )
    )

    total = len(X)

    max_error = float(
        np.max(
            np.abs(
                actual_probabilities
                - expected_probabilities
            )
        )
    )

    agreement = matched / total

    print()
    print("=" * 60)
    print("MODEL VERIFICATION")
    print("=" * 60)

    print("Verification samples:", total)

    print(
        "Matched predictions:",
        f"{matched}/{total}"
    )

    print(
        f"Prediction agreement: "
        f"{agreement * 100:.4f}%"
    )

    print(
        f"Maximum probability error: "
        f"{max_error:.12e}"
    )

    if matched != total:

        raise RuntimeError(
            "Prediction verification failed"
        )

    if max_error > 1e-10:

        raise RuntimeError(
            "Probability verification failed"
        )

    print("Verification: PASS")

    return {
        "verification_samples": total,
        "matched_predictions": matched,
        "prediction_agreement": agreement,
        "max_probability_error": max_error
    }


# ==========================================
# C++ number formatting
# ==========================================

def cpp_double(value):

    text = format(
        float(value),
        ".17g"
    )

    if (
        "." not in text
        and "e" not in text.lower()
    ):

        text += ".0"

    return text


# ==========================================
# Generate C++ header
# ==========================================

def generate_header(
    config,
    nodes,
    roots,
    probabilities
):

    window_size = int(
        config["window_size"]
    )

    sample_interval = int(
        config["sample_interval_ms"]
    )

    stride = int(
        config["stride"]
    )

    confidence = float(
        config["confidence_threshold"]
    )

    lines = []

    lines.extend([
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        "// ====================================",
        "// Motion Beat Fast Edge AI Model",
        "// Generated by export_fast_model.py",
        "// Version: V0.11.1",
        "// ====================================",
        "",
        "namespace FastAI {",
        "",
        f"static constexpr int AI_WINDOW = {window_size};",
        f"static constexpr int AI_STRIDE = {stride};",
        f"static constexpr int AI_SAMPLE_MS = {sample_interval};",
        f"static constexpr int AI_WINDOW_MS = {window_size * sample_interval};",
        "static constexpr int AI_FEATURES = 81;",
        "static constexpr int AI_CLASSES = 5;",
        f"static constexpr int AI_TREES = {len(roots)};",
        f"static constexpr int AI_NODES = {len(nodes)};",
        f"static constexpr int AI_LEAVES = {len(probabilities)};",
        f"static constexpr float AI_CONFIDENCE_THRESHOLD = {cpp_double(confidence)}f;",
        "",
        "static const char* const AI_LABELS[5] = {",
        '    "Idle",',
        '    "Vertical",',
        '    "Horizontal",',
        '    "Circle",',
        '    "Unknown"',
        "};",
        "",
        "struct TreeNode {",
        "    int32_t feature;",
        "    double threshold;",
        "    int32_t left;",
        "    int32_t right;",
        "    int32_t leaf;",
        "};",
        "",
        "static const TreeNode NODES[AI_NODES] = {"
    ])

    # Decision tree nodes.

    for node in nodes:

        feature = node["feature"]

        threshold = cpp_double(
            node["threshold"]
        )

        left = node["left"]

        right = node["right"]

        leaf = node["leaf"]

        lines.append(
            f"    {{ {feature}, "
            f"{threshold}, "
            f"{left}, "
            f"{right}, "
            f"{leaf} }},"
        )

    lines.extend([
        "};",
        "",
        "static const int32_t ROOTS[AI_TREES] = {"
    ])

    # Tree root indices.

    for root in roots:

        lines.append(
            f"    {root},"
        )

    lines.extend([
        "};",
        "",
        "static const double LEAF_PROBS[AI_LEAVES][AI_CLASSES] = {"
    ])

    # Leaf probability distributions.

    for probability in probabilities:

        values = ", ".join(
            cpp_double(value)
            for value in probability
        )

        lines.append(
            f"    {{ {values} }},"
        )

    lines.extend([
        "};",
        "",
        "// ====================================",
        "// Random Forest inference",
        "// ====================================",
        "",
        "inline int predictGesture(",
        "    const float* features,",
        "    float* confidence = nullptr",
        ") {",
        "",
        "    double votes[AI_CLASSES] = {0.0};",
        "",
        "    for (int t = 0; t < AI_TREES; ++t) {",
        "",
        "        int32_t index = ROOTS[t];",
        "",
        "        while (true) {",
        "",
        "            const TreeNode& node = NODES[index];",
        "",
        "            if (node.feature < 0) {",
        "",
        "                for (int c = 0; c < AI_CLASSES; ++c) {",
        "",
        "                    votes[c] += LEAF_PROBS[node.leaf][c];",
        "",
        "                }",
        "",
        "                break;",
        "            }",
        "",
        "            const double value =",
        "                static_cast<double>(features[node.feature]);",
        "",
        "            if (value <= node.threshold) {",
        "",
        "                index = node.left;",
        "",
        "            } else {",
        "",
        "                index = node.right;",
        "",
        "            }",
        "        }",
        "    }",
        "",
        "    int bestClass = 0;",
        "",
        "    for (int c = 1; c < AI_CLASSES; ++c) {",
        "",
        "        if (votes[c] > votes[bestClass]) {",
        "",
        "            bestClass = c;",
        "",
        "        }",
        "    }",
        "",
        "    if (confidence != nullptr) {",
        "",
        "        *confidence = static_cast<float>(",
        "            votes[bestClass] / AI_TREES",
        "        );",
        "",
        "    }",
        "",
        "    return bestClass;",
        "}",
        "",
        "} // namespace FastAI",
        ""
    ])

    HEADER_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    HEADER_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return HEADER_PATH.stat().st_size


# ==========================================
# Main
# ==========================================

def main():

    print()
    print("=" * 60)
    print("V0.11.1 Fast Model Export")
    print("=" * 60)

    model, config = load_model()

    window_size = int(
        config["window_size"]
    )

    print("Model:", MODEL_PATH)

    print(
        "Window:",
        window_size,
        "samples"
    )

    print(
        "Window duration:",
        config["window_ms"],
        "ms"
    )

    print(
        "Features:",
        model.n_features_in_
    )

    print(
        "Trees:",
        len(model.estimators_)
    )

    nodes, roots, probabilities = (
        convert_forest(model)
    )

    print("Total nodes:", len(nodes))

    print(
        "Total leaves:",
        len(probabilities)
    )

    verification = verify_model(
        model,
        config,
        nodes,
        roots,
        probabilities
    )

    header_bytes = generate_header(
        config,
        nodes,
        roots,
        probabilities
    )

    metrics = {
        "version": "V0.11.1",
        "window_size": window_size,
        "window_ms": config["window_ms"],
        "sample_interval_ms": config["sample_interval_ms"],
        "stride": config["stride"],
        "features": int(model.n_features_in_),
        "classes": LABELS,
        "trees": len(roots),
        "nodes": len(nodes),
        "leaves": len(probabilities),
        "header_bytes": header_bytes,
        "header_kib": header_bytes / 1024,
        "header_path": str(HEADER_PATH),
        **verification
    }

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with RESULT_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2
        )

    print()
    print("=" * 60)
    print("EXPORT RESULT")
    print("=" * 60)

    print(
        "Window size:",
        window_size
    )

    print(
        "Window duration:",
        config["window_ms"],
        "ms"
    )

    print(
        "AI update interval:",
        config["stride"]
        * config["sample_interval_ms"],
        "ms"
    )

    print("Trees:", len(roots))

    print("Nodes:", len(nodes))

    print("Leaves:", len(probabilities))

    print(
        f"Header size: "
        f"{header_bytes / 1024:.2f} KiB"
    )

    print("Header:", HEADER_PATH)

    print("Metrics:", RESULT_PATH)

    print("Original model: PRESERVED")

    print("Verification: PASS")

    print("V0.11.1 COMPLETE")

    print("=" * 60)


if __name__ == "__main__":

    main()
