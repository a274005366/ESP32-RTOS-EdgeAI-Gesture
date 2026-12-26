
import argparse
import csv
import time
from pathlib import Path
from datetime import datetime

import serial
import matplotlib.pyplot as plt

FIELDS = (
    "uptime_ms core_mode priority_mode button_mode "
    "sample_hz ai_hz feature_avg_us inference_avg_us "
    "queue_drops timing_errors queue_depth queue_peak "
    "mutex_avg_us mutex_max_us semaphore_wakes "
    "button_polls button_presses free_heap jitter_max_us"
).split()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--port", default="COM4")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--label", default="baseline")

    args = parser.parse_args()

    root = (
        Path("results/rtos")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    root.mkdir(parents=True, exist_ok=True)

    rows = []

    print("=" * 60)
    print("Motion Beat - FreeRTOS Benchmark")
    print("=" * 60)
    print("Port:", args.port)
    print("Duration:", args.seconds, "seconds")
    print("Test:", args.label)
    print("Output:", root)
    print("=" * 60)

    with serial.Serial(
        args.port,
        115200,
        timeout=0.25
    ) as ser, (root / "rtos.csv").open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f, (root / "serial.txt").open(
        "w",
        encoding="utf-8"
    ) as log:

        writer = csv.DictWriter(
            f,
            fieldnames=["host_time", "label"] + FIELDS
        )

        writer.writeheader()

        start = time.monotonic()

        end = start + args.seconds

        try:

            while time.monotonic() < end:

                line = ser.readline().decode(
                    "utf-8",
                    errors="replace"
                ).strip()

                if not line:
                    continue

                log.write(line + "\n")

                if line.startswith("TASK_CORE,"):
                    print(line)

                if line.startswith("BUTTON,"):
                    print(line)

                if not line.startswith("RTOS,"):
                    continue

                parts = line.split(",")[1:]

                if len(parts) != len(FIELDS):
                    print("Invalid RTOS packet:", line)
                    continue

                try:
                    values = [float(x) for x in parts]

                except ValueError:
                    continue

                row = dict(zip(FIELDS, values))

                rows.append(row)

                writer.writerow(
                    dict(
                        row,
                        host_time=datetime.now().isoformat(),
                        label=args.label
                    )
                )

                f.flush()

                elapsed = time.monotonic() - start

                print("\n" + "=" * 60)

                print(
                    f"Elapsed: {elapsed:.1f}"
                    f" / {args.seconds} seconds"
                )

                for key, value in row.items():
                    print(f"{key:24s}: {value}")

                print("=" * 60)

        except KeyboardInterrupt:

            print("\nTest stopped by user.")

    if not rows:

        print("No RTOS packets received.")
        print("Check firmware and COM port.")
        print("Serial log:", root / "serial.txt")

        return

    graph_fields = [
        "sample_hz",
        "ai_hz",
        "feature_avg_us",
        "inference_avg_us",
        "queue_peak",
        "mutex_avg_us",
        "jitter_max_us",
        "free_heap"
    ]

    timestamps = [
        row["uptime_ms"] / 1000
        for row in rows
    ]

    for key in graph_fields:

        values = [
            row[key]
            for row in rows
        ]

        plt.figure(figsize=(10, 5))

        plt.plot(
            timestamps,
            values,
            marker="o"
        )

        plt.title(
            f"FreeRTOS Benchmark - {key}"
        )

        plt.xlabel("Device uptime (s)")
        plt.ylabel(key)

        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            root / (key + ".png"),
            dpi=150
        )

        plt.close()

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETED")
    print("=" * 60)

    print("RTOS packets:", len(rows))
    print("CSV:", root / "rtos.csv")
    print("Graphs:", len(graph_fields))
    print("Output folder:", root)


if __name__ == "__main__":
    main()
