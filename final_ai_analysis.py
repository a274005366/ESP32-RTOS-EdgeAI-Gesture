from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "final_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    RESULTS / "fast_models" / "model_comparison.csv"
)

df = df.sort_values("window_size").reset_index(drop=True)

df["model"] = df["window_size"].apply(
    lambda n: f"W{int(n)}"
)

models = df["model"].tolist()

colors = [
    "#16A34A" if model == "W30" else "#94A3B8"
    for model in models
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def save(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[SAVED] {filename}")


def bar(
    values,
    title,
    ylabel,
    filename,
    decimals=2,
    ymax=None,
):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars = ax.bar(
        models,
        values,
        color=colors,
        width=0.58,
    )

    ax.set_title(
        title,
        fontweight="bold",
        pad=15,
    )

    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        ymax if ymax is not None
        else max(values) * 1.2,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.{decimals}f}"
            for v in values
        ],
        padding=5,
    )

    ax.grid(
        axis="y",
        alpha=0.2,
        linestyle="--",
    )

    ax.set_axisbelow(True)

    save(fig, filename)


# ==========================================
# 14: Overall Accuracy
# ==========================================

bar(
    df["accuracy"] * 100,
    "Overall Gesture Classification Accuracy",
    "Accuracy (%)",
    "14_model_accuracy.png",
    ymax=110,
)


# ==========================================
# 15: Game Gesture Accuracy
# ==========================================

bar(
    df["game_accuracy"] * 100,
    "Game Gesture Recognition Accuracy",
    "Accuracy (%)",
    "15_game_accuracy.png",
    ymax=110,
)


# ==========================================
# 16: Transition Latency
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(df))
width = 0.34

b1 = ax.bar(
    x - width / 2,
    df["transition_median_ms"],
    width,
    color="#2563EB",
    label="Median",
)

b2 = ax.bar(
    x + width / 2,
    df["transition_p95_ms"],
    width,
    color="#EAB308",
    label="P95",
)

ax.bar_label(b1, fmt="%.0f", padding=4)
ax.bar_label(b2, fmt="%.0f", padding=4)

ax.set_xticks(x)
ax.set_xticklabels(models)

ax.set_title(
    "Gesture Transition Latency",
    fontweight="bold",
)

ax.set_ylabel("Latency (ms)")
ax.set_ylim(0, 2400)
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "16_transition_latency.png")


# ==========================================
# 17: Accuracy and Latency Trade-off
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

for _, row in df.iterrows():

    selected = row["model"] == "W30"

    ax.scatter(
        row["transition_median_ms"],
        row["game_accuracy"] * 100,
        s=200 if selected else 100,
        color="#16A34A" if selected else "#64748B",
        zorder=3,
    )

    offset = (10, -18) if row["model"] == "W25" else (10, 8)

    ax.annotate(
        row["model"],
        (
            row["transition_median_ms"],
            row["game_accuracy"] * 100,
        ),
        xytext=offset,
        textcoords="offset points",
        fontweight="bold" if selected else "normal",
    )

ax.set_title(
    "Accuracy vs Transition Latency",
    fontweight="bold",
)

ax.set_xlabel("Median Transition Latency (ms)")
ax.set_ylabel("Game Gesture Accuracy (%)")

ax.set_xlim(350, 1750)
ax.set_ylim(90, 102)

ax.grid(alpha=0.2)

save(fig, "17_accuracy_latency_tradeoff.png")


# ==========================================
# 18: Model Selection Score
# ==========================================

bar(
    df["selection_score"],
    "Model Selection Score",
    "Selection Score",
    "18_model_selection_score.png",
    decimals=4,
    ymax=1.1,
)


# ==========================================
# 19: Model Complexity
# ==========================================

bar(
    df["nodes"],
    "Random Forest Model Complexity",
    "Number of Nodes",
    "19_model_nodes.png",
    decimals=0,
)


# ==========================================
# 20: W30 Gesture Accuracy
# ==========================================

w30 = df.loc[df["window_size"] == 30].iloc[0]

gestures = [
    "Vertical",
    "Horizontal",
    "Circle",
]

accuracy = [
    w30["vertical_accuracy"] * 100,
    w30["horizontal_accuracy"] * 100,
    w30["circle_accuracy"] * 100,
]

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(
    gestures,
    accuracy,
    color=[
        "#2684FF",
        "#EAB308",
        "#22C55E",
    ],
    width=0.55,
)

ax.bar_label(
    bars,
    labels=[f"{v:.2f}%" for v in accuracy],
    padding=5,
)

ax.set_title(
    "W30 Gesture Recognition Accuracy",
    fontweight="bold",
)

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 110)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "20_w30_gesture_accuracy.png")


# ==========================================
# 21: Transition Success Rate
# ==========================================

bar(
    df["transition_success_rate"] * 100,
    "Gesture Transition Success Rate",
    "Success Rate (%)",
    "21_transition_success.png",
    ymax=110,
)


# ==========================================
# 22: False Trigger Rate
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

b1 = ax.bar(
    x - width / 2,
    df["idle_false_trigger_rate"] * 100,
    width,
    color="#64748B",
    label="Idle",
)

b2 = ax.bar(
    x + width / 2,
    df["unknown_false_trigger_rate"] * 100,
    width,
    color="#DC2626",
    label="Unknown",
)

ax.bar_label(b1, fmt="%.2f%%", padding=4)
ax.bar_label(b2, fmt="%.2f%%", padding=4)

ax.set_xticks(x)
ax.set_xticklabels(models)

ax.set_title(
    "False Trigger Rate Comparison",
    fontweight="bold",
)

ax.set_ylabel("False Trigger Rate (%)")
ax.set_ylim(0, 22)
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "22_false_trigger_rate.png")


# ==========================================
# Export AI summary
# ==========================================

df.to_csv(
    OUTPUT / "ai_model_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

w100 = df.loc[df["window_size"] == 100].iloc[0]

median_reduction = (
    1 - w30["transition_median_ms"]
    / w100["transition_median_ms"]
) * 100

p95_reduction = (
    1 - w30["transition_p95_ms"]
    / w100["transition_p95_ms"]
) * 100

report = f"""
FINAL EDGE AI MODEL ANALYSIS
========================================

Selected model: W30

Window size: 30 samples
Nominal window duration: 600 ms

Overall accuracy:
{w30["accuracy"] * 100:.2f}%

Game gesture accuracy:
{w30["game_accuracy"] * 100:.2f}%

Transition success rate:
{w30["transition_success_rate"] * 100:.2f}%

Median transition latency:
{w30["transition_median_ms"]:.0f} ms

P95 transition latency:
{w30["transition_p95_ms"]:.0f} ms

Median latency reduction vs W100:
{median_reduction:.2f}%

P95 latency reduction vs W100:
{p95_reduction:.2f}%

Model selection score:
{w30["selection_score"]:.6f}

Random Forest nodes:
{int(w30["nodes"])}

Idle false trigger rate:
{w30["idle_false_trigger_rate"] * 100:.2f}%

Unknown false trigger rate:
{w30["unknown_false_trigger_rate"] * 100:.2f}%

LIMITATIONS
----------------------------------------
Window duration is not end-to-end latency.
Transition latency is not CPU inference time.
Model selection scores depend on evaluation criteria.
The W30 score advantage over W20 and W25 is small.
These results are from the model comparison dataset.
They should not be interpreted as live game accuracy.
"""

(OUTPUT / "ai_analysis_summary.txt").write_text(
    report,
    encoding="utf-8",
)

print(report)

print("=" * 50)
print("FINAL AI ANALYSIS COMPLETED")
print(f"Output: {OUTPUT}")
print("=" * 50)