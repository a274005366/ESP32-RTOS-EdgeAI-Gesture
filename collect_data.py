
import serial
import serial.tools.list_ports
import csv
import time
from pathlib import Path
from datetime import datetime

BAUD = 115200
REPEATS = 30
SAMPLES = 100

GESTURES = {
    0: "靜止不動",
    1: "上下揮動",
    2: "左右揮動",
    3: "畫圈",
    4: "隨機動作"
}

# 自動建立資料集資料夾
folder = Path(__file__).parent / "dataset"
folder.mkdir(exist_ok=True)

session = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = folder / f"gesture_{session}.csv"

# 選擇 ESP32 連接埠
ports = list(serial.tools.list_ports.comports())

if not ports:
    raise SystemExit("找不到 COM Port")

print("\n可用的 COM Port：")

for i, port in enumerate(ports):
    print(f"{i + 1}: {port.device} - {port.description}")

choice = int(input("請輸入編號：")) - 1

if not 0 <= choice < len(ports):
    raise SystemExit("編號錯誤")

port = ports[choice].device

print(f"連接 {port}...")

with serial.Serial(port, BAUD, timeout=0.2) as ser:
    time.sleep(3)
    ser.write(b"s")
    time.sleep(0.3)
    ser.reset_input_buffer()

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "timestamp", "ax", "ay", "az",
            "gx", "gy", "gz", "label",
            "trial", "session"
        ])

        completed = 0
        total = len(GESTURES) * REPEATS

        try:
            for label, name in GESTURES.items():

                print("\n======================")
                print(f"準備收集：{name}")
                print("======================")

                input("準備好後按 Enter")

                trial = 1

                while trial <= REPEATS:

                    print(f"\n{name}：第 {trial}/{REPEATS} 次")

                    for sec in range(3, 0, -1):
                        print(sec, flush=True)
                        time.sleep(1)

                    ser.reset_input_buffer()

                    print("開始！", flush=True)
                    ser.write(str(label).encode())

                    rows = []
                    deadline = time.monotonic() + 4

                    while len(rows) < SAMPLES:
                        if time.monotonic() > deadline:
                            break

                        line = ser.readline().decode(
                            errors="ignore"
                        ).strip()

                        parts = line.split(",")

                        if len(parts) != 8:
                            continue

                        try:
                            timestamp = int(parts[0])
                            values = [
                                float(x) for x in parts[1:7]
                            ]
                            received_label = int(parts[7])
                        except ValueError:
                            continue

                        if received_label != label:
                            continue

                        rows.append([
                            timestamp, *values, label,
                            trial, session
                        ])

                    ser.write(b"s")

                    print("停止！", flush=True)

                    valid = len(rows) == SAMPLES

                    if valid:
                        valid = all(
                            15 <= rows[i][0] - rows[i-1][0] <= 25
                            for i in range(1, len(rows))
                        )

                    if valid:
                        writer.writerows(rows)
                        f.flush()

                        completed += 1
                        trial += 1

                        print(
                            f"儲存成功！進度："
                            f"{completed}/{total}"
                        )
                    else:
                        print("資料不完整，重新收集")

                    time.sleep(1)

        except KeyboardInterrupt:
            print("\n手動停止，已完成的資料會保留。")

        finally:
            ser.write(b"s")

print("\n資料儲存位置：")
print(filename)
