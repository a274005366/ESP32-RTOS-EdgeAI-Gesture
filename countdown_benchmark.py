import argparse
import csv
import time
import statistics
from pathlib import Path
from datetime import datetime

import serial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BAUD_RATE = 115200
TARGET_MS = 3000.0
TIMEOUT_SECONDS = 45


def save_csv(path, rows, fields):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def run_trial(ser, session, mode, log_file):

    ser.reset_input_buffer()

    command = f"COUNTDOWN,ARM,{session}\n"

    ser.write(command.encode())
    ser.flush()

    trial_start = time.perf_counter()

    countdown_start = None
    previous_time = None

    resets = 0
    intervals = []
    events = []

    seen_numbers = []

    print("\n" + "=" * 60)
    print(f"Trial {session} | Mode: {mode}")
    print("=" * 60)

    if mode == "idle":
        print("Keep the sensor still.")
    else:
        print("Move the sensor when countdown shows 2.")
        print("Then keep still until START.")

    result = {
        "session": session,
        "mode": mode,
        "status": "TIMEOUT",
        "resets": 0,
        "duration_ms": "",
        "error_ms": "",
        "absolute_error_ms": "",
        "interval_3_to_2_ms": "",
        "interval_2_to_1_ms": "",
        "interval_1_to_start_ms": "",
        "total_wait_ms": "",
        "passed": 0
    }

    try:

        while (
            time.perf_counter() - trial_start
            < TIMEOUT_SECONDS
        ):

            raw = ser.readline()
            now = time.perf_counter()

            if not raw:
                continue

            line = raw.decode(
                "utf-8",
                errors="replace"
            ).strip()

            if not line:
                continue

            elapsed_ms = (
                now - trial_start
            ) * 1000

            log_file.write(
                f"{session},{elapsed_ms:.3f},{line}\n"
            )

            parts = line.split(",")

            if len(parts) != 3:
                continue

            if parts[0] != "COUNTDOWN":
                continue

            if parts[1] != str(session):
                continue

            state = parts[2]

            events.append({
                "session": session,
                "mode": mode,
                "elapsed_ms": round(elapsed_ms, 3),
                "state": state
            })

            print(
                f"[{elapsed_ms:9.3f} ms] "
                f"{state}"
            )

            if state == "WAIT":
                continue

            if state == "RESET":

                resets += 1

                countdown_start = None
                previous_time = None

                intervals = []
                seen_numbers = []

                print(
                    "RESET detected. "
                    "Keep still again."
                )

                continue

            if state == "3":

                countdown_start = now
                previous_time = now

                intervals = []
                seen_numbers = ["3"]

                continue

            if state in ("2", "1"):

                if previous_time is not None:

                    interval_ms = (
                        now - previous_time
                    ) * 1000

                    intervals.append(interval_ms)

                previous_time = now
                seen_numbers.append(state)

                continue

            if state == "START":

                result["status"] = "START"

                result["total_wait_ms"] = round(
                    elapsed_ms,
                    3
                )

                if countdown_start is not None:

                    duration_ms = (
                        now - countdown_start
                    ) * 1000

                    error_ms = (
                        duration_ms - TARGET_MS
                    )

                    result["duration_ms"] = round(
                        duration_ms,
                        3
                    )

                    result["error_ms"] = round(
                        error_ms,
                        3
                    )

                    result["absolute_error_ms"] = round(
                        abs(error_ms),
                        3
                    )

                if previous_time is not None:

                    intervals.append(
                        (now - previous_time) * 1000
                    )

                sequence_ok = (
                    seen_numbers == ["3", "2", "1"]
                )

                if (
                    sequence_ok
                    and len(intervals) == 3
                ):

                    result[
                        "interval_3_to_2_ms"
                    ] = round(intervals[0], 3)

                    result[
                        "interval_2_to_1_ms"
                    ] = round(intervals[1], 3)

                    result[
                        "interval_1_to_start_ms"
                    ] = round(intervals[2], 3)

                timing_ok = (
                    result["absolute_error_ms"] != ""
                    and result["absolute_error_ms"] <= 100
                )

                reset_ok = (
                    resets == 0
                    if mode == "idle"
                    else resets >= 1
                )

                result["passed"] = int(
                    sequence_ok
                    and timing_ok
                    and reset_ok
                )

                break

            if state == "CANCELLED":

                result["status"] = "CANCELLED"
                break

    finally:

        ser.write(
            f"COUNTDOWN,CANCEL,{session}\n".encode()
        )

        ser.flush()

    result["resets"] = resets

    print("-" * 60)
    print("Trial result")

    for key, value in result.items():
        print(f"{key:28s}: {value}")

    print("-" * 60)

    return result, events


def create_graphs(output, results):

    valid = [
        r for r in results
        if r["duration_ms"] != ""
    ]

    if not valid:
        return

    labels = [
        str(r["session"])
        for r in valid
    ]

    durations = [
        float(r["duration_ms"])
        for r in valid
    ]

    errors = [
        float(r["error_ms"])
        for r in valid
    ]

    reset_counts = [
        int(r["resets"])
        for r in results
    ]

    all_labels = [
        str(r["session"])
        for r in results
    ]

    # Graph 1: Countdown duration

    plt.figure(figsize=(10, 5))

    plt.plot(
        labels,
        durations,
        marker="o",
        label="Measured duration"
    )

    plt.axhline(
        3000,
        linestyle="--",
        label="Target: 3000 ms"
    )

    plt.xlabel("Trial")
    plt.ylabel("Duration (ms)")
    plt.title("Hardware Countdown Duration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / "countdown_duration.png",
        dpi=180
    )

    plt.close()

    # Graph 2: Countdown error

    plt.figure(figsize=(10, 5))

    plt.bar(labels, errors)

    plt.axhline(0, linestyle="--")

    plt.xlabel("Trial")
    plt.ylabel("Signed error (ms)")
    plt.title("Countdown Timing Error")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / "countdown_error.png",
        dpi=180
    )

    plt.close()

    # Graph 3: Countdown resets

    plt.figure(figsize=(10, 5))

    plt.bar(all_labels, reset_counts)

    plt.xlabel("Trial")
    plt.ylabel("Reset count")
    plt.title("Countdown Reset Events")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / "countdown_resets.png",
        dpi=180
    )

    plt.close()

    # Graph 4: One-second intervals

    complete = [
        r for r in valid
        if r["interval_3_to_2_ms"] != ""
    ]

    if complete:

        plt.figure(figsize=(10, 5))

        interval_fields = [
            "interval_3_to_2_ms",
            "interval_2_to_1_ms",
            "interval_1_to_start_ms"
        ]

        interval_labels = [
            "3 to 2",
            "2 to 1",
            "1 to START"
        ]

        for field, label in zip(
            interval_fields,
            interval_labels
        ):

            plt.plot(
                [
                    str(r["session"])
                    for r in complete
                ],
                [
                    float(r[field])
                    for r in complete
                ],
                marker="o",
                label=label
            )

        plt.axhline(
            1000,
            linestyle="--",
            label="Target: 1000 ms"
        )

        plt.xlabel("Trial")
        plt.ylabel("Interval (ms)")
        plt.title("Countdown Interval Stability")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output / "countdown_intervals.png",
            dpi=180
        )

        plt.close()


def create_summary(output, results):

    lines = []

    lines.append("=" * 60)
    lines.append("COUNTDOWN BENCHMARK SUMMARY")
    lines.append("=" * 60)

    for mode in ("idle", "reset", "all"):

        group = [
            r for r in results
            if mode == "all" or r["mode"] == mode
        ]

        if not group:
            continue

        valid = [
            r for r in group
            if r["duration_ms"] != ""
        ]

        passed = sum(
            r["passed"] for r in group
        )

        started = sum(
            r["status"] == "START"
            for r in group
        )

        total_resets = sum(
            r["resets"] for r in group
        )

        lines.append("")
        lines.append(f"Mode: {mode}")
        lines.append(f"Total trials: {len(group)}")
        lines.append(f"Successful starts: {started}")
        lines.append(f"Passed trials: {passed}")
        lines.append(f"Total resets: {total_resets}")

        lines.append(
            f"Pass rate: "
            f"{passed / len(group) * 100:.2f}%"
        )

        if valid:

            durations = [
                float(r["duration_ms"])
                for r in valid
            ]

            abs_errors = [
                float(r["absolute_error_ms"])
                for r in valid
            ]

            mean_ms = statistics.mean(durations)

            std_ms = statistics.pstdev(durations)

            lines.append(
                f"Mean duration: {mean_ms:.3f} ms"
            )

            lines.append(
                f"Minimum duration: "
                f"{min(durations):.3f} ms"
            )

            lines.append(
                f"Maximum duration: "
                f"{max(durations):.3f} ms"
            )

            lines.append(
                f"Standard deviation: "
                f"{std_ms:.3f} ms"
            )

            lines.append(
                f"Mean absolute error: "
                f"{statistics.mean(abs_errors):.3f} ms"
            )

            lines.append(
                f"Maximum absolute error: "
                f"{max(abs_errors):.3f} ms"
            )

    summary = "\n".join(lines)

    print("\n" + summary)

    (output / "summary.txt").write_text(
        summary,
        encoding="utf-8"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        default="COM4"
    )

    parser.add_argument(
        "--idle-trials",
        type=int,
        default=10
    )

    parser.add_argument(
        "--reset-trials",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if (
        args.idle_trials < 0
        or args.reset_trials < 0
        or args.idle_trials + args.reset_trials == 0
    ):
        parser.error("Invalid trial counts.")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = (
        Path("results")
        / "countdown"
        / timestamp
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []
    all_events = []

    modes = (
        ["idle"] * args.idle_trials
        + ["reset"] * args.reset_trials
    )

    result_fields = [
        "session",
        "mode",
        "status",
        "resets",
        "duration_ms",
        "error_ms",
        "absolute_error_ms",
        "interval_3_to_2_ms",
        "interval_2_to_1_ms",
        "interval_1_to_start_ms",
        "total_wait_ms",
        "passed"
    ]

    event_fields = [
        "session",
        "mode",
        "elapsed_ms",
        "state"
    ]

    print("=" * 60)
    print("Motion Beat - Hardware Timer Benchmark")
    print("=" * 60)
    print(f"Port: {args.port}")
    print(f"Idle trials: {args.idle_trials}")
    print(f"Reset trials: {args.reset_trials}")
    print(f"Output: {output}")
    print("=" * 60)

    try:

        with serial.Serial(
            args.port,
            BAUD_RATE,
            timeout=0.05,
            write_timeout=2
        ) as ser:

            time.sleep(2)

            ser.reset_input_buffer()

            with open(
                output / "serial.txt",
                "w",
                encoding="utf-8"
            ) as log_file:

                for session, mode in enumerate(
                    modes,
                    start=1
                ):

                    print(
                        f"\nPreparing trial "
                        f"{session}/{len(modes)}"
                    )

                    if mode == "reset":

                        input(
                            "Keep still. Press ENTER "
                            "when ready to test RESET..."
                        )

                    else:

                        print(
                            "Keep sensor still..."
                        )

                        time.sleep(1)

                    result, events = run_trial(
                        ser,
                        session,
                        mode,
                        log_file
                    )

                    results.append(result)
                    all_events.extend(events)

                    log_file.flush()

                    save_csv(
                        output / "countdown.csv",
                        results,
                        result_fields
                    )

                    save_csv(
                        output / "events.csv",
                        all_events,
                        event_fields
                    )

                    time.sleep(0.5)

    except KeyboardInterrupt:

        print("\nBenchmark stopped by user.")

    except serial.SerialException as e:

        print(f"\nSerial error: {e}")

    finally:

        if results:

            save_csv(
                output / "countdown.csv",
                results,
                result_fields
            )

            save_csv(
                output / "events.csv",
                all_events,
                event_fields
            )

            create_graphs(output, results)

            create_summary(output, results)

        print("\n" + "=" * 60)
        print("BENCHMARK FINISHED")
        print(f"Recorded trials: {len(results)}")
        print(f"Output folder: {output}")
        print("=" * 60)


if __name__ == "__main__":
    main()