
import argparse
import csv
import json
import random
import re
import time

from collections import Counter
from datetime import datetime
from pathlib import Path

import serial
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================
# V0.8 Edge AI Device Evaluation
# =====================================

LABELS = [
    "Idle",
    "Vertical",
    "Horizontal",
    "Circle",
    "Unknown"
]

INSTRUCTIONS = {
    "Idle": "Keep the sensor completely still",
    "Vertical": "Move the sensor UP and DOWN",
    "Horizontal": "Move the sensor LEFT and RIGHT",
    "Circle": "Move the sensor in CIRCLES",
    "Unknown": "Use irregular or mixed movements"
}

BAUD_RATE = 115200
TRIALS_PER_CLASS = 10

PREPARE_SECONDS = 3
TEST_SECONDS = 5
WARMUP_SECONDS = 2.4

RANDOM_SEED = 42

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results" / "device_evaluation"

PATTERN = re.compile(
    r"Raw:\s*(\w+)\s*\|\s*"
    r"Output:\s*(\w+)\s*\|\s*"
    r"Conf:\s*([\d.]+)%\s*\|\s*"
    r"Feature:\s*(\d+)\s*us\s*\|\s*"
    r"AI:\s*(\d+)\s*us"
)


def parse_prediction(line):

    match = PATTERN.search(line)

    if match is None:
        return None

    raw, output, confidence, feature, inference = (
        match.groups()
    )

    if raw not in LABELS or output not in LABELS:
        return None

    return {
        "raw": raw,
        "output": output,
        "confidence": float(confidence),
        "feature_us": int(feature),
        "inference_us": int(inference)
    }


def wait_for_device(ser):

    print("\nWaiting for ESP32...")

    deadline = time.monotonic() + 20

    while time.monotonic() < deadline:

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        result = parse_prediction(line)

        if result is not None:

            print("ESP32 V0.7 detected!")
            print(line)

            return

    raise RuntimeError(
        "No valid V0.7 AI output received. "
        "Check COM port and firmware."
    )


def countdown():

    for second in range(
        PREPARE_SECONDS, 0, -1
    ):

        print(
            f"Prepare: {second}",
            flush=True
        )

        time.sleep(1)


def collect_trial(ser, expected, trial_id):

    ser.reset_input_buffer()

    print("\nGO! " + INSTRUCTIONS[expected])
    print("Keep doing the gesture for 5 seconds.")

    start = time.monotonic()

    records = []
    last_display = -1

    while True:

        elapsed = time.monotonic() - start

        if elapsed >= TEST_SECONDS:
            break

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        elapsed = time.monotonic() - start

        if elapsed >= TEST_SECONDS:
            break

        prediction = parse_prediction(line)

        if prediction is not None:

            prediction["trial"] = trial_id
            prediction["expected"] = expected
            prediction["elapsed_s"] = round(
                elapsed, 4
            )

            prediction["evaluated"] = (
                elapsed >= WARMUP_SECONDS
            )

            records.append(prediction)

        remaining = max(
            0,
            int(TEST_SECONDS - elapsed + 0.999)
        )

        if remaining != last_display:

            print(
                f"\rRemaining: {remaining}s   ",
                end="",
                flush=True
            )

            last_display = remaining

    print("\nSTOP! Rest the sensor.")

    valid = [
        r for r in records
        if r["evaluated"]
    ]

    # At 5 Hz, the evaluation window
    # should contain about 13 predictions.

    if len(valid) < 8:

        print("Insufficient AI samples.")

        return None, records

    votes = Counter(
        r["output"] for r in valid
    )

    ranked = votes.most_common()

    # Ties are treated as Unknown.

    if (
        len(ranked) > 1
        and ranked[0][1] == ranked[1][1]
    ):

        predicted = "Unknown"

    else:

        predicted = ranked[0][0]

    raw_votes = Counter(
        r["raw"] for r in valid
    )

    raw_ranked = raw_votes.most_common()

    if (
        len(raw_ranked) > 1
        and raw_ranked[0][1] == raw_ranked[1][1]
    ):

        raw_predicted = "Unknown"

    else:

        raw_predicted = raw_ranked[0][0]

    correct = int(predicted == expected)

    avg_confidence = np.mean([
        r["confidence"] for r in valid
    ])

    result = {
        "trial": trial_id,
        "expected": expected,
        "predicted": predicted,
        "raw_predicted": raw_predicted,
        "correct": correct,
        "samples": len(valid),
        "avg_confidence": round(
            float(avg_confidence), 4
        ),
        "avg_feature_us": round(
            float(np.mean([
                r["feature_us"] for r in valid
            ])), 4
        ),
        "avg_inference_us": round(
            float(np.mean([
                r["inference_us"] for r in valid
            ])), 4
        )
    }

    return result, records


def save_csv(path, rows):

    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def generate_report(
    trials,
    predictions,
    output_dir
):

    if not trials:

        print("No completed trials.")
        return

    y_true = [
        t["expected"] for t in trials
    ]

    y_pred = [
        t["predicted"] for t in trials
    ]

    y_raw = [
        t["raw_predicted"] for t in trials
    ]

    accuracy = accuracy_score(
        y_true, y_pred
    )

    raw_accuracy = accuracy_score(
        y_true, y_raw
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    valid_predictions = [
        p for p in predictions
        if p["evaluated"]
    ]

    feature_times = [
        p["feature_us"]
        for p in valid_predictions
    ]

    inference_times = [
        p["inference_us"]
        for p in valid_predictions
    ]

    compute_times = [
        p["feature_us"] + p["inference_us"]
        for p in valid_predictions
    ]

    per_class_accuracy = {}

    for label in LABELS:

        group = [
            t for t in trials
            if t["expected"] == label
        ]

        if group:

            per_class_accuracy[label] = (
                sum(t["correct"] for t in group)
                / len(group)
            )

        else:

            per_class_accuracy[label] = None

    metrics = {
        "version": "V0.8",
        "firmware": "V0.7",
        "timestamp": datetime.now().isoformat(),
        "completed_trials": len(trials),
        "planned_trials": (
            len(LABELS) * TRIALS_PER_CLASS
        ),
        "correct_trials": int(sum(
            t["correct"] for t in trials
        )),
        "accuracy": float(accuracy),
        "raw_accuracy": float(raw_accuracy),
        "trials_per_class": TRIALS_PER_CLASS,
        "test_seconds": TEST_SECONDS,
        "warmup_seconds": WARMUP_SECONDS,
        "random_seed": RANDOM_SEED,
        "evaluated_predictions": len(
            valid_predictions
        ),
        "avg_feature_us": float(
            np.mean(feature_times)
        ),
        "avg_inference_us": float(
            np.mean(inference_times)
        ),
        "avg_compute_ms": float(
            np.mean(compute_times) / 1000
        ),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }

    save_csv(
        output_dir / "device_trials.csv",
        trials
    )

    save_csv(
        output_dir / "device_predictions.csv",
        predictions
    )

    with open(
        output_dir / "device_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # =================================
    # Chart 1: Confusion matrix
    # =================================

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS
    )

    plt.title(
        f"ESP32 Device Confusion Matrix\n"
        f"Accuracy: {accuracy * 100:.2f}%"
    )

    plt.xlabel("Predicted Gesture")
    plt.ylabel("Actual Gesture")

    plt.tight_layout()

    plt.savefig(
        output_dir / "device_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # =================================
    # Chart 2: Accuracy per gesture
    # =================================

    values = [
        per_class_accuracy[label] * 100
        if per_class_accuracy[label] is not None
        else 0
        for label in LABELS
    ]

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        LABELS,
        values,
        color=[
            "#64748b",
            "#2563eb",
            "#16a34a",
            "#9333ea",
            "#d97706"
        ]
    )

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.1f}%",
            ha="center"
        )

    plt.axhline(
        accuracy * 100,
        linestyle="--",
        color="black",
        label="Overall accuracy"
    )

    plt.ylim(0, 110)
    plt.ylabel("Accuracy (%)")
    plt.title("Real Device Accuracy by Gesture")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "device_class_accuracy.png",
        dpi=300
    )

    plt.close()

    # =================================
    # Chart 3: AI processing latency
    # =================================

    plt.figure(figsize=(9, 5))

    plt.hist(
        np.array(compute_times) / 1000,
        bins=20,
        color="#2563eb",
        edgecolor="white"
    )

    plt.xlabel("Processing Time (ms)")
    plt.ylabel("Count")
    plt.title("ESP32 AI Processing Time")
    plt.tight_layout()

    plt.savefig(
        output_dir / "device_latency.png",
        dpi=300
    )

    plt.close()

    # =================================
    # Final report
    # =================================

    print("\n" + "=" * 55)
    print("V0.8 DEVICE EVALUATION RESULTS")
    print("=" * 55)

    print(
        f"Completed trials : {len(trials)}"
    )

    print(
        f"Correct trials   : "
        f"{metrics['correct_trials']}"
    )

    print(
        f"Device accuracy  : "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Raw AI accuracy  : "
        f"{raw_accuracy * 100:.2f}%"
    )

    print(
        f"Avg feature time : "
        f"{metrics['avg_feature_us']:.2f} us"
    )

    print(
        f"Avg AI inference : "
        f"{metrics['avg_inference_us']:.2f} us"
    )

    print(
        f"Avg compute time : "
        f"{metrics['avg_compute_ms']:.3f} ms"
    )

    print("\nAccuracy by gesture:")

    for label in LABELS:

        value = per_class_accuracy[label]

        if value is None:
            print(f"{label:12s}: N/A")
        else:
            print(
                f"{label:12s}: "
                f"{value * 100:.2f}%"
            )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    ))

    print("Results saved to:")
    print(output_dir)

    print("=" * 55)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        default="COM4"
    )

    args = parser.parse_args()

    session = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = RESULT_DIR / session

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    schedule = [
        label
        for label in LABELS
        for _ in range(TRIALS_PER_CLASS)
    ]

    random.Random(
        RANDOM_SEED
    ).shuffle(schedule)

    trials = []
    predictions = []

    print("=" * 55)
    print("V0.8 ESP32 EDGE AI DEVICE EVALUATION")
    print("=" * 55)

    print(f"Port: {args.port}")
    print(f"Total trials: {len(schedule)}")
    print("Prepare: 3 seconds")
    print("Gesture: 5 seconds")
    print("Warmup excluded: 2.4 seconds")
    print("Evaluation: Majority voting")

    try:

        with serial.Serial(
            args.port,
            BAUD_RATE,
            timeout=0.1
        ) as ser:

            time.sleep(2)

            ser.reset_input_buffer()

            wait_for_device(ser)

            input(
                "\nPress ENTER to start..."
            )

            for index, expected in enumerate(
                schedule, start=1
            ):

                while True:

                    print("\n" + "-" * 55)

                    print(
                        f"TRIAL {index}/{len(schedule)}"
                    )

                    print(
                        f"GESTURE: {expected.upper()}"
                    )

                    print(
                        INSTRUCTIONS[expected]
                    )

                    input(
                        "Press ENTER when ready..."
                    )

                    countdown()

                    result, records = collect_trial(
                        ser,
                        expected,
                        index
                    )

                    if result is None:

                        print(
                            "Trial not counted. "
                            "Please repeat."
                        )

                        continue

                    trials.append(result)

                    predictions.extend(records)

                    if result["correct"]:
                        status = "CORRECT"
                    else:
                        status = "INCORRECT"

                    print(
                        f"Expected : {expected}"
                    )

                    print(
                        f"Predicted: "
                        f"{result['predicted']}"
                    )

                    print(
                        f"Result   : {status}"
                    )

                    current_accuracy = (
                        sum(
                            t["correct"]
                            for t in trials
                        )
                        / len(trials)
                        * 100
                    )

                    print(
                        f"Running accuracy: "
                        f"{current_accuracy:.2f}%"
                    )

                    # Save after every completed trial

                    save_csv(
                        output_dir / "device_trials.csv",
                        trials
                    )

                    save_csv(
                        output_dir /
                        "device_predictions.csv",
                        predictions
                    )

                    break

    except KeyboardInterrupt:

        print("\nTest interrupted by user.")

    except (serial.SerialException, RuntimeError) as e:

        print(f"\nDevice error: {e}")

    finally:

        if trials:

            generate_report(
                trials,
                predictions,
                output_dir
            )

        else:

            print("No completed trials to evaluate.")


if __name__ == "__main__":

    main()
