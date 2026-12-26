from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "final_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load feature importance
df = pd.read_csv(
    ROOT / "results" / "feature_importance.csv"
)

# Fix unnamed feature column
df = df.rename(
    columns={df.columns[0]: "feature"}
)

df["importance"] = pd.to_numeric(
    df["importance"],
    errors="raise",
)

df = df.sort_values(
    "importance",
    ascending=False,
).reset_index(drop=True)

df["importance_percent"] = (
    df["importance"] * 100
)

# Sensor classification
def sensor_type(name):

    name = str(name).lower()

    if name.startswith(("gx_", "gy_", "gz_")):
        return "Gyroscope"

    if name.startswith(("ax_", "ay_", "az_")):
        return "Accelerometer"

    return "Other"


df["sensor_type"] = df["feature"].apply(
    sensor_type
)

# Plot settings
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

COLORS = {
    "Gyroscope": "#2563EB",
    "Accelerometer": "#16A34A",
    "Other": "#94A3B8",
}

# ==========================================
# 23: Top 20 Feature Importance
# ==========================================

top = df.head(20).iloc[::-1]

fig, ax = plt.subplots(figsize=(10, 9))

bars = ax.barh(
    top["feature"],
    top["importance_percent"],
    color=[
        COLORS[t]
        for t in top["sensor_type"]
    ],
)

ax.bar_label(
    bars,
    labels=[
        f"{v:.2f}%"
        for v in top["importance_percent"]
    ],
    padding=5,
)

ax.set_title(
    "Top 20 Feature Importance",
    fontsize=17,
    fontweight="bold",
    pad=18,
)

ax.set_xlabel("Feature Importance (%)")

ax.set_xlim(
    0,
    top["importance_percent"].max() * 1.22,
)

ax.grid(
    axis="x",
    alpha=0.2,
    linestyle="--",
)

ax.set_axisbelow(True)

ax.legend(
    handles=[
        Patch(
            color=COLORS["Gyroscope"],
            label="Gyroscope",
        ),
        Patch(
            color=COLORS["Accelerometer"],
            label="Accelerometer",
        ),
        Patch(
            color=COLORS["Other"],
            label="Other",
        ),
    ],
    loc="lower right",
)

fig.tight_layout()

fig.savefig(
    OUTPUT / "23_feature_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# ==========================================
# 24: Sensor Feature Importance
# ==========================================

sensor_summary = df.groupby(
    "sensor_type"
)["importance_percent"].sum()

fig, ax = plt.subplots(figsize=(8, 5.5))

bars = ax.bar(
    sensor_summary.index,
    sensor_summary.values,
    color=[
        COLORS[t]
        for t in sensor_summary.index
    ],
    width=0.5,
)

ax.bar_label(
    bars,
    labels=[
        f"{v:.2f}%"
        for v in sensor_summary.values
    ],
    padding=5,
)

ax.set_title(
    "Feature Importance by Sensor Type",
    fontsize=16,
    fontweight="bold",
)

ax.set_ylabel("Summed Feature Importance (%)")

ax.set_ylim(
    0,
    sensor_summary.max() * 1.2,
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUTPUT / "24_sensor_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# Export summaries
df.to_csv(
    OUTPUT / "feature_importance_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

sensor_summary.to_csv(
    OUTPUT / "sensor_importance_summary.csv",
    encoding="utf-8-sig",
)

report = (
    "FEATURE IMPORTANCE ANALYSIS\n"
    "========================================\n"
    f"Feature count: {len(df)}\n"
    f"Importance sum: {df['importance'].sum():.6f}\n\n"
    "Sensor importance:\n"
    f"{sensor_summary.to_string()}\n\n"
    "LIMITATIONS\n"
    "----------------------------------------\n"
    "Source: results/feature_importance.csv\n"
    "The exact source model version is unverified.\n"
    "Do not attribute these values to W30 without verification.\n"
    "Sensor grouping is based on feature name prefixes.\n"
    "Feature importance does not establish causality.\n"
)

(
    OUTPUT / "feature_analysis_summary.txt"
).write_text(
    report,
    encoding="utf-8",
)

print(report)

print("=" * 50)
print("FINAL FEATURE ANALYSIS COMPLETED")
print(f"Output: {OUTPUT}")
print("=" * 50)