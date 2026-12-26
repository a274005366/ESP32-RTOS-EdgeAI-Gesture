# Motion Beat — ESP32 FreeRTOS & Edge AI

## 基於 FreeRTOS 與 Edge AI 之即時體感節奏遊戲系統

Real-Time Motion Rhythm Game Based on FreeRTOS and Edge AI

**Final Version：V0.13.0 — Hardware Timer Countdown Edition**

## 1. 專題簡介

本專題以 ESP32 微處理機為核心，結合 MPU6050 六軸慣性感測器、FreeRTOS 即時作業系統及 Edge AI 機器學習模型，實現即時手勢辨識與體感節奏遊戲。

系統直接於 ESP32 端完成感測資料擷取、特徵萃取與 AI 推論，再透過 UART 將辨識結果傳送至電腦端，由 Pygame 實現遊戲畫面、音樂播放及分數計算。

玩家不需要使用傳統鍵盤控制遊戲，而是透過上下揮動、左右揮動及畫圓等手勢完成節奏挑戰。

## 2. 系統特色

- ESP32 雙核心任務分配
- FreeRTOS 多任務即時排程
- MPU6050 六軸感測資料擷取
- Random Forest Edge AI 手勢辨識
- 81 維特徵萃取
- 50 Hz 感測器取樣頻率
- 10 Hz AI 辨識更新頻率
- Queue 跨任務資料傳輸
- Mutex 串列通訊資源保護
- GPIO Interrupt 實體按鈕控制
- Binary Semaphore 任務同步
- Hardware Timer 三秒 Idle 倒數
- UART 雙向通訊
- Pygame 體感節奏遊戲
- 即時效能監測與自動化實驗工具

## 3. 硬體設備

| 設備 | 數量 | 用途 |
|---|---:|---|
| ESP32 | 1 | 微處理機與 Edge AI 運算 |
| MPU6050 / GY-521 | 1 | 六軸動作感測 |
| LED | 3 | 手勢辨識狀態顯示 |
| LED 限流電阻 | 3 | LED 電流限制 |
| Push Button | 1 | 遊戲暫停與繼續 |
| Breadboard | 1 | 電路連接 |
| USB Cable | 1 | 電源與 UART 通訊 |
| Jumper Wire | 若干 | 硬體接線 |

## 4. GPIO 腳位配置

| 元件 | ESP32 GPIO | 功能 |
|---|---|---|
| MPU6050 SDA | GPIO21 | I2C Data |
| MPU6050 SCL | GPIO22 | I2C Clock |
| LED 1 | GPIO25 | Vertical |
| LED 2 | GPIO26 | Horizontal |
| LED 3 | GPIO27 | Circle |
| Push Button | GPIO32 | Pause / Resume |

實體按鈕使用 INPUT_PULLUP，按下時為 LOW。

## 5. 系統架構

```mermaid
flowchart TD
    MPU[MPU6050] -->|I2C 400 kHz| SENSOR[Sensor Task]
    SENSOR -->|Sample Queue| AI[Edge AI Task]
    AI --> FEATURE[81-Dimensional Features]
    FEATURE --> RF[Random Forest]
    RF --> RESULT[Gesture Prediction]
    RESULT -->|Result Queue| LED[LED Task]
    RESULT --> COUNTDOWN[Countdown Task]
    RESULT --> UART[UART Communication]
    BUTTON[Physical Button] --> GPIOISR[GPIO ISR]
    GPIOISR --> SEM[Binary Semaphore]
    SEM --> BTASK[Button Task]
    BTASK --> UART
    TIMER[Hardware Timer] --> TIMERISR[Timer ISR]
    TIMERISR --> TIMERSEM[Timer Semaphore]
    TIMERSEM --> COUNTDOWN
    COUNTDOWN --> UART
    UART <-->|USB Serial| GAME[Pygame Motion Beat]
    MONITOR[Monitor Task] --> UART
```

## 6. FreeRTOS 任務設計

正式配置採用雙核心分工，並提高 AI Task 的任務優先權。

| Task | Core | Priority | 功能 |
|---|---:|---:|---|
| Sensor Task | 0 | 3 | 50 Hz 感測器資料擷取 |
| AI Task | 1 | 4 | 特徵萃取與手勢推論 |
| LED Task | 1 | 1 | 手勢狀態顯示 |
| Button Task | 0 | 2 | 按鈕事件處理 |
| Monitor Task | 0 | 1 | 系統效能監測 |
| Countdown Task | 0 | 2 | Idle 判斷與硬體倒數 |

### FreeRTOS Communication

| 機制 | 系統用途 |
|---|---|
| Queue | 感測資料與辨識結果傳輸 |
| Mutex | 保護 UART 共用輸出資源 |
| Binary Semaphore | GPIO 與 Timer 中斷通知 |
| Critical Section | 保護跨核心共享狀態 |
| Task Priority | 控制任務排程優先順序 |
| Core Affinity | 指定任務執行核心 |

## 7. Edge AI 手勢辨識

### 手勢分類

| Class | Gesture | 說明 |
|---:|---|---|
| 0 | Idle | 靜置 |
| 1 | Vertical | 上下揮動 |
| 2 | Horizontal | 左右揮動 |
| 3 | Circle | 畫圓 |
| 4 | Unknown | 未知動作 |

### 模型參數

| 項目 | 設定 |
|---|---|
| Model | Random Forest |
| Sensor Axes | 6 |
| Sampling Rate | 50 Hz |
| Sampling Period | 20 ms |
| Window Size | 30 samples |
| Nominal Window Duration | 600 ms |
| Sliding Window Stride | 5 samples |
| Prediction Interval | 100 ms |
| Feature Dimensions | 81 |
| Confidence Threshold | 50% |

模型於電腦端完成訓練後，轉換為 C++ 模型程式，部署至 ESP32。

遊戲執行期間不需要透過網路或電腦進行 AI 推論。

### LED 與遊戲介面同步回饋

本系統透過三顆不同顏色的實體 LED，即時呈現 Edge AI 手勢辨識結果，並將 LED 顏色與 Pygame 音遊介面中的手勢顏色統一，使玩家能同時獲得硬體與軟體的視覺回饋。

- **Vertical：** 對應 LED 亮起。
- **Horizontal：** 對應 LED 亮起。
- **Circle：** 對應 LED 亮起。
- **Unknown：** LED 閃爍，提示目前動作無法有效辨識。
- **Idle：** 所有 LED 熄滅，表示目前處於靜置辨識狀態。

LED Task 透過 FreeRTOS Result Queue 接收 AI Task 的辨識結果，獨立執行 GPIO 輸出控制，不需要由電腦端控制 LED。

ESP32 同時透過 UART 將辨識結果傳送至 Pygame，使實體 LED 與遊戲介面使用相同的手勢分類及顏色對應，實現軟硬體整合的即時視覺回饋。

## 8. Hardware Timer 倒數機制

玩家按下 Enter 後，電腦透過 UART 傳送倒數啟動指令。

ESP32 等待新的 Idle 辨識結果，並啟動 Hardware Timer。當 AI 持續辨識為 Idle 達三秒後，ESP32 傳送 START 指令，電腦才開始播放音樂及執行遊戲。

### Timer 設定

| 項目 | 設定 |
|---|---|
| Timer Frequency | 1 MHz |
| Timer Resolution | 1 μs |
| Alarm Interval | 1,000,000 ticks |
| Interrupt Period | 1 second |
| Countdown Duration | 3 seconds |
| AI Timeout | 300 ms |

```mermaid
flowchart TD
    A[Press Enter] --> B[Wait for Fresh AI Prediction]
    B --> C{Idle?}
    C -->|No| B
    C -->|Yes| D[Start Hardware Timer]
    D --> E[Display 3]
    E --> F{Idle Maintained?}
    F -->|No| R[Reset Timer]
    R --> B
    F -->|Yes| G[Hardware Timer Interrupt]
    G --> H{Three Interrupts?}
    H -->|No| I[Update Countdown Number]
    I --> F
    H -->|Yes| J[Recheck AI State]
    J -->|Invalid| R
    J -->|Valid| K[Send START]
    K --> L[Start Motion Beat]
```

## 9. 實驗結果

### Experiment A–D：FreeRTOS Performance Benchmark

各組測試時間為 60 秒。

| 指標 | A：雙核心 | B：單核心 | C：高優先權 | D：Polling |
|---|---:|---:|---:|---:|
| Sampling Rate (Hz) | 50 | 50 | 50 | 50 |
| AI Rate (Hz) | 10 | 10 | 10 | 10 |
| Feature Time (ms) | 2.234 | 2.248 | 2.229 | 2.279 |
| Inference Time (ms) | 0.275 | 0.357 | 0.246 | 0.206 |
| Total Computation (ms) | 2.509 | 2.605 | 2.475 | 2.484 |
| Queue Drops | 0 | 0 | 0 | 0 |
| Timing Errors | 0 | 0 | 0 | 0 |
| Queue Peak | 5 | 5 | 5 | 5 |
| Maximum Jitter (μs) | 977 | 799 | 994 | 978 |
| Button Events | 11 | 11 | 11 | 11 |
| Semaphore Wakes | 11 | 11 | 11 | 0 |
| Free Heap (bytes) | 309632 | 309632 | 309632 | 310896 |

### 實驗分析

四組配置均維持 50 Hz 感測器取樣與 10 Hz AI 更新頻率，且未觀察到 Queue 資料遺失或取樣時序錯誤。

C 組具有本次測試中最低的平均特徵萃取與推論合計時間，因此選為正式配置。

Polling 模式每秒執行約 100 次按鈕輪詢，而 Semaphore 模式不需要在閒置期間執行週期性按鈕輪詢。

上述效能數值取自各組最後一筆監測資料。由於部分統計值自 ESP32 開機後累計，且各組開機時間不同，因此不應將結果視為嚴格控制條件下的因果比較。

### Experiment E：Hardware Timer Countdown

| 項目 | 結果 |
|---|---:|
| Total Trials | 15 |
| Idle Trials | 10 |
| Reset Trials | 5 |
| Successful Starts | 15 |
| Timing Acceptance | 15/15 |
| Mean Countdown Duration | 約 3000.4 ms |
| Mean Absolute Error | 約 0.8 ms |
| Maximum Absolute Error | 約 2.45 ms |
| Idle Reset Events | 0 |
| Motion Reset Events | 12 |

所有倒數測試均符合 ±100 ms 的系統驗收標準。

### Experiment F：Boundary Testing

| Test | Result |
|---|---|
| Continuous Movement | PASS |
| Movement During Final Second | PASS |
| Repeated Countdown Reset | PASS |
| USB Disconnection | PASS |
| Repeated Enter Input | PASS |
| Restart After Reset | PASS |

六項功能邊界測試皆通過。

## 10. 微處理機課程技術整合

| Laboratory | 專題應用 |
|---|---|
| LAB01 GPIO | LED 與實體按鈕 |
| LAB03 UART / I2C | 電腦通訊與 MPU6050 |
| LAB04 Timer / Interrupt | 硬體倒數與 GPIO 中斷 |
| LAB05 FreeRTOS | 多任務、優先權與核心分配 |
| LAB06 FreeRTOS Communication | Queue、Semaphore、Mutex |

## 11. 開發環境

- Visual Studio Code
- PlatformIO
- Arduino Framework for ESP32
- C / C++
- Python
- Pygame
- PySerial
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Git / GitHub

## 12. 執行方式

### Firmware Upload

```powershell
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -t upload --upload-port COM4
```

### Motion Beat Game

```powershell
& "$env:USERPROFILE\.platformio\penv\Scripts\python.exe" motion_beat/countdown_mode.py
```

### FreeRTOS Benchmark

```powershell
& "$env:USERPROFILE\.platformio\penv\Scripts\python.exe" rtos_benchmark.py --port COM4 --seconds 60 --label final_test
```

### Hardware Timer Benchmark

```powershell
& "$env:USERPROFILE\.platformio\penv\Scripts\python.exe" countdown_benchmark.py --port COM4 --idle-trials 10 --reset-trials 5
```

執行遊戲或 Benchmark 前，必須先關閉其他使用相同 COM Port 的程式。

## 13. 版本演進

| Version | Development Milestone |
|---|---|
| V0.3 | 手勢資料蒐集 |
| V0.4 | AI 模型訓練與優化 |
| V0.5 | ESP32 Edge AI 部署 |
| V0.6 | Sliding Window 即時辨識 |
| V0.7 | Confidence Threshold |
| V0.8 | 連續手勢辨識測試 |
| V0.9 | 手勢事件與實體按鈕 |
| V0.10 | Motion Beat 節奏遊戲 |
| V0.11 | 快速辨識模型與遊戲介面優化 |
| V0.12 | FreeRTOS 進階效能分析 |
| V0.13 | Hardware Timer Idle 倒數與系統驗證 |

## 14. 系統限制

- AI 辨識結果受訓練資料、使用者動作及感測器方向影響。
- 600 ms 滑動視窗可能造成手勢辨識延遲。
- 三秒靜置是以 AI 持續辨識為 Idle 作為判定依據。
- 倒數時間由電腦端接收 UART 訊息的時間差測得，包含通訊與任務排程延遲，並非硬體計時器的獨立精度測量。
- AI Timeout 尚未進行獨立故障注入實驗。
- 本系統為微處理機課程實作原型。

## 15. 結論

本專題成功整合 ESP32、FreeRTOS、Edge AI、Hardware Timer、GPIO Interrupt、I2C 與 UART 等微處理機技術，完成具有即時手勢辨識能力的體感節奏遊戲。

透過多任務排程、雙核心分工及任務間同步機制，系統能穩定維持感測器取樣與 AI 推論頻率，並透過硬體計時器實現由 AI 狀態控制的遊戲啟動流程。

本專題展示微處理機即時系統與嵌入式人工智慧在互動娛樂應用上的整合能力。

## 成果展示影片

[觀看 Motion Beat 系統成果影片](demo/MotionBeat_Demo.mp4)