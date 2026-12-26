from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# V0.13.0 Final Experiment Analysis
# ==========================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "final_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "A": "20261226_144422_448074",
    "B": "20261226_144859_443954",
    "C": "20261226_145414_925556",
    "D": "20261226_145849_039068",
}

EXPECTED_MODES = {
    "A": (2, 0, 1),
    "B": (1, 0, 1),
    "C": (2, 1, 1),
    "D": (2, 0, 0),
}

LABELS = {
    "A": "A: Dual Core",
    "B": "B: Single Core",
    "C": "C: High Priority",
    "D": "D: Polling",
}

COLORS = [
    "#2563EB",
    "#64748B",
    "#16A34A",
    "#EAB308",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# ==========================================
# Load official RTOS data
# ==========================================

rows = []
histories = {}

for group, folder in RUNS.items():

    path = RESULTS / "rtos" / folder / "rtos.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Empty CSV: {path}")

    row = df.iloc[-1].copy()

    actual = (
        int(row["core_mode"]),
        int(row["priority_mode"]),
        int(row["button_mode"]),
    )

    if actual != EXPECTED_MODES[group]:
        raise ValueError(
            f"Incorrect configuration: {group}: {actual}"
        )

    histories[group] = df

    row["group"] = group
    row["source_folder"] = folder
    row["records"] = len(df)

    row["feature_ms"] = (
        row["feature_avg_us"] / 1000
    )

    row["inference_ms"] = (
        row["inference_avg_us"] / 1000
    )

    row["total_ms"] = (
        row["feature_ms"]
        + row["inference_ms"]
    )

    row["mutex_max_ms"] = (
        row["mutex_max_us"] / 1000
    )

    row["heap_kib"] = (
        row["free_heap"] / 1024
    )

    row["polls_per_uptime_sec"] = (
        row["button_polls"]
        / (row["uptime_ms"] / 1000)
    )

    rows.append(row)

summary = pd.DataFrame(rows).set_index("group")

summary.to_csv(
    OUTPUT / "rtos_final_summary.csv",
    encoding="utf-8-sig",
)

# ==========================================
# Plot helpers
# ==========================================

def save_plot(fig, filename):

    fig.tight_layout()

    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[SAVED] {path.name}")


def bar_chart(
    groups,
    values,
    title,
    ylabel,
    filename,
    decimals=3,
):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    colors = [
        COLORS[list(RUNS).index(g)]
        for g in groups
    ]

    bars = ax.bar(
        [LABELS[g] for g in groups],
        values,
        color=colors,
        width=0.55,
    )

    ax.set_title(title, fontweight="bold", pad=16)
    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.22,
        linestyle="--",
    )

    ax.set_axisbelow(True)

    ymax = max(values) if len(values) else 0

    ax.set_ylim(
        0,
        ymax * 1.22 if ymax > 0 else 1,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.{decimals}f}"
            for v in values
        ],
        padding=5,
    )

    save_plot(fig, filename)


groups = list(RUNS)

# ==========================================
# 01: Single vs Dual Core
# ==========================================

bar_chart(
    ["A", "B"],
    summary.loc[["A", "B"], "total_ms"].tolist(),
    "Single-Core vs Dual-Core Computation",
    "Computation Time (ms)",
    "01_core_comparison.png",
)

# ==========================================
# 02: Task Priority
# ==========================================

bar_chart(
    ["A", "C"],
    summary.loc[["A", "C"], "total_ms"].tolist(),
    "Normal vs High AI Task Priority",
    "Computation Time (ms)",
    "02_priority_comparison.png",
)

# ==========================================
# 03: Semaphore vs Polling
# ==========================================

bar_chart(
    ["A", "D"],
    summary.loc[
        ["A", "D"],
        "polls_per_uptime_sec"
    ].tolist(),
    "Semaphore vs Periodic Polling",
    "Average Periodic Polls / Uptime Second",
    "03_button_comparison.png",
    decimals=2,
)

# ==========================================
# 04: Sensor and AI Update Rate
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(groups))
width = 0.32

b1 = ax.bar(
    x - width / 2,
    summary["sample_hz"],
    width,
    label="Sensor",
    color="#2563EB",
)

b2 = ax.bar(
    x + width / 2,
    summary["ai_hz"],
    width,
    label="AI",
    color="#16A34A",
)

ax.set_xticks(x)
ax.set_xticklabels(
    [LABELS[g] for g in groups]
)

ax.set_title(
    "Sensor and AI Update Frequency",
    fontweight="bold",
)

ax.set_ylabel("Frequency (Hz)")
ax.set_ylim(0, 65)
ax.legend()
ax.bar_label(b1, fmt="%.0f", padding=4)
ax.bar_label(b2, fmt="%.0f", padding=4)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_plot(fig, "04_update_frequency.png")

# ==========================================
# 05: Queue Peak
# ==========================================

bar_chart(
    groups,
    summary["queue_peak"].tolist(),
    "Maximum Sample Queue Occupancy",
    "Queue Items",
    "05_queue_peak.png",
    decimals=0,
)

# ==========================================
# 06: Sampling Jitter
# ==========================================

bar_chart(
    groups,
    summary["jitter_max_us"].tolist(),
    "Maximum Sampling Jitter",
    "Jitter (us)",
    "06_sampling_jitter.png",
    decimals=0,
)

# ==========================================
# 07: Free Heap
# ==========================================

bar_chart(
    groups,
    summary["heap_kib"].tolist(),
    "Available Heap Memory",
    "Free Heap (KiB)",
    "07_free_heap.png",
    decimals=2,
)

# ==========================================
# 08: AI Computation Breakdown
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

feature = summary["feature_ms"].to_numpy()
inference = summary["inference_ms"].to_numpy()

ax.bar(
    groups,
    feature,
    color="#2563EB",
    label="Feature Extraction",
    width=0.55,
)

ax.bar(
    groups,
    inference,
    bottom=feature,
    color="#16A34A",
    label="AI Inference",
    width=0.55,
)

for i, total in enumerate(summary["total_ms"]):

    ax.text(
        i,
        total + 0.04,
        f"{total:.3f} ms",
        ha="center",
    )

ax.set_title(
    "Edge AI Computation Breakdown",
    fontweight="bold",
)

ax.set_ylabel("Computation Time (ms)")
ax.set_ylim(0, 3.3)
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_plot(fig, "08_ai_breakdown.png")

# ==========================================
# 09: Mutex Average Wait
# ==========================================

bar_chart(
    groups,
    summary["mutex_avg_us"].tolist(),
    "Average UART Mutex Waiting Time",
    "Waiting Time (us)",
    "09_mutex_average.png",
)

# ==========================================
# 10: Mutex Maximum Wait
# ==========================================

bar_chart(
    groups,
    summary["mutex_max_ms"].tolist(),
    "Maximum UART Mutex Waiting Time",
    "Waiting Time (ms)",
    "10_mutex_maximum.png",
)

# ==========================================
# 11: Queue Drops and Timing Errors
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(groups))

b1 = ax.bar(
    x - 0.17,
    summary["queue_drops"],
    0.34,
    label="Queue Drops",
    color="#2563EB",
)

b2 = ax.bar(
    x + 0.17,
    summary["timing_errors"],
    0.34,
    label="Timing Errors",
    color="#DC2626",
)

ax.bar_label(b1, fmt="%.0f", padding=5)
ax.bar_label(b2, fmt="%.0f", padding=5)

ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.set_ylim(0, 1)

ax.set_title(
    "RTOS Data and Timing Reliability",
    fontweight="bold",
)

ax.set_ylabel("Cumulative Error Count")
ax.legend()

save_plot(fig, "11_system_reliability.png")

# ==========================================
# 12: Hardware Timer Countdown
# ==========================================

countdown_path = (
    RESULTS
    / "countdown"
    / "20261226_152358_835507"
    / "countdown.csv"
)

if countdown_path.exists():

    cd = pd.read_csv(countdown_path)

    required = {
        "mode",
        "duration_ms",
        "resets",
    }

    if required.issubset(cd.columns):

        cd["duration_ms"] = pd.to_numeric(
            cd["duration_ms"],
            errors="coerce",
        )

        valid = cd.dropna(
            subset=["duration_ms"]
        ).copy()

        if not valid.empty:

            valid["error_ms"] = (
                valid["duration_ms"] - 3000
            )

            valid["absolute_error_ms"] = (
                valid["error_ms"].abs()
            )

            trials = np.arange(
                1, len(valid) + 1
            )

            colors = [
                "#2563EB"
                if str(mode).lower() == "idle"
                else "#EAB308"
                for mode in valid["mode"]
            ]

            fig, ax = plt.subplots(
                figsize=(10, 5.5)
            )

            ax.bar(
                trials,
                valid["error_ms"],
                color=colors,
            )

            ax.axhline(
                0,
                color="black",
                linewidth=1,
            )

            ax.set_title(
                "Hardware Timer Countdown Error",
                fontweight="bold",
            )

            ax.set_xlabel("Trial")
            ax.set_ylabel(
                "UART-Observed Error (ms)"
            )

            ax.set_xticks(trials)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)

            save_plot(
                fig,
                "12_countdown_error.png",
            )

            # Reset count

            fig, ax = plt.subplots(
                figsize=(10, 5.5)
            )

            bars = ax.bar(
                trials,
                valid["resets"],
                color=colors,
            )

            ax.bar_label(
                bars,
                fmt="%.0f",
                padding=4,
            )

            ax.set_title(
                "Countdown Reset Events",
                fontweight="bold",
            )

            ax.set_xlabel("Trial")
            ax.set_ylabel("Reset Count")
            ax.set_xticks(trials)

            ax.set_ylim(
                0,
                max(valid["resets"]) + 1,
            )

            save_plot(
                fig,
                "13_countdown_resets.png",
            )

            stats = valid.groupby("mode").agg(
                trials=("duration_ms", "count"),
                mean_ms=("duration_ms", "mean"),
                min_ms=("duration_ms", "min"),
                max_ms=("duration_ms", "max"),
                mae_ms=("absolute_error_ms", "mean"),
                max_error_ms=(
                    "absolute_error_ms", "max"
                ),
                resets=("resets", "sum"),
            )

            stats.to_csv(
                OUTPUT / "countdown_summary.csv",
                encoding="utf-8-sig",
            )

            print("\nCOUNTDOWN SUMMARY")
            print(stats.round(3))

else:

    print("[WARNING] Countdown CSV not found.")

# ==========================================
# 14: Export experiment comparison
# ==========================================

a = summary.loc["A", "total_ms"]
b = summary.loc["B", "total_ms"]
c = summary.loc["C", "total_ms"]

dual_improvement = (b - a) / b * 100
priority_improvement = (a - c) / a * 100

report = f"""
V0.13.0 FINAL EXPERIMENT REPORT
========================================

Official RTOS configurations:
A: Dual Core / Normal Priority / Semaphore
B: Single Core / Normal Priority / Semaphore
C: Dual Core / High Priority / Semaphore
D: Dual Core / Normal Priority / Polling

Dual-core observed computation reduction:
{dual_improvement:.3f}%

High-priority observed computation reduction:
{priority_improvement:.3f}%

Final selected configuration: C

IMPORTANT LIMITATIONS
----------------------------------------
RTOS values use the last record of each run.
Several metrics are cumulative since boot.
Uptime and motion workload may differ.
Observed differences do not establish causality.
Countdown error is measured at the UART receiver.
Periodic polling counters exclude release checks.
"""

(OUTPUT / "analysis_summary.txt").write_text(
    report,
    encoding="utf-8",
)

print("\nRTOS FINAL SUMMARY")

print(
    summary[
        [
            "sample_hz",
            "ai_hz",
            "feature_ms",
            "inference_ms",
            "total_ms",
            "queue_drops",
            "timing_errors",
        ]
    ].round(3)
)

print(report)

print("\n" + "=" * 50)
print("FINAL ANALYSIS COMPLETED")
print(f"Output: {OUTPUT}")
print("=" * 50)