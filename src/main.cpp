
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <esp_timer.h>
#include <math.h>
#include <string.h>
#include "gesture_model.h"

// =====================================
// V0.7 FreeRTOS + Edge AI
// Performance Monitoring & Stability
// =====================================

#define SDA_PIN 21
#define SCL_PIN 22

#define LED1 25
#define LED2 26
#define LED3 27

#define SAMPLE_MS 20
#define SAMPLES 100
#define STRIDE 10
#define AXES 6

#define CONFIDENCE_THRESHOLD 0.50f
#define STABLE_COUNT 2
#define REPORT_MS 10000
#define RESULT_TIMEOUT_MS 3000

static_assert(AI_FEATURES == 81,
              "Model must use 81 features");

Adafruit_MPU6050 mpu;

// =====================================
// Data structures
// =====================================

struct SensorData {
    uint32_t timestamp;
    float value[AXES];
};

struct AIResult {
    int rawGesture;
    int gesture;
    float confidence;
    uint32_t featureTime;
    uint32_t inferenceTime;
};

struct PerformanceStats {

    uint32_t sensorAttempts = 0;
    uint32_t sensorSamples = 0;
    uint32_t droppedSamples = 0;
    uint32_t invalidSamples = 0;
    uint32_t timingErrors = 0;

    uint32_t aiCount = 0;
    uint32_t lowConfidence = 0;

    uint64_t featureTotal = 0;
    uint64_t inferenceTotal = 0;

    uint32_t featureMin = UINT32_MAX;
    uint32_t featureMax = 0;

    uint32_t inferenceMin = UINT32_MAX;
    uint32_t inferenceMax = 0;

    uint32_t gestureCount[5] = {0};
};

PerformanceStats stats;

portMUX_TYPE statsMux =
    portMUX_INITIALIZER_UNLOCKED;

QueueHandle_t sensorQueue;
QueueHandle_t resultQueue;

TaskHandle_t sensorHandle = nullptr;
TaskHandle_t aiHandle = nullptr;
TaskHandle_t ledHandle = nullptr;
TaskHandle_t monitorHandle = nullptr;

// =====================================
// Feature extraction
// Same order as optimize_model.py
// =====================================

void extractFeatures(
    const float data[SAMPLES][AXES],
    float features[AI_FEATURES]
) {

    int index = 0;

    double means[AXES] = {0};
    double stds[AXES] = {0};

    // ---------------------------------
    // 1. Basic 36 features
    // ---------------------------------

    for (int a = 0; a < AXES; a++) {

        double sum = 0;
        double sumSq = 0;

        double minimum = data[0][a];
        double maximum = data[0][a];

        for (int i = 0; i < SAMPLES; i++) {

            double x = data[i][a];

            sum += x;
            sumSq += x * x;

            if (x < minimum)
                minimum = x;

            if (x > maximum)
                maximum = x;
        }

        double mean = sum / SAMPLES;
        double variance = 0;

        for (int i = 0; i < SAMPLES; i++) {

            double d = data[i][a] - mean;

            variance += d * d;
        }

        double sd = sqrt(variance / SAMPLES);

        means[a] = mean;
        stds[a] = sd;

        features[index++] = mean;
        features[index++] = sd;
        features[index++] = minimum;
        features[index++] = maximum;
        features[index++] = maximum - minimum;
        features[index++] = sqrt(sumSq / SAMPLES);
    }

    // ---------------------------------
    // 2. Temporal 30 features
    // ---------------------------------

    for (int a = 0; a < AXES; a++) {

        double absSum = 0;
        double diffSum = 0;

        double firstHalf = 0;
        double secondHalf = 0;

        for (int i = 1; i < SAMPLES; i++) {

            double dx =
                (double)data[i][a] -
                data[i - 1][a];

            absSum += fabs(dx);
            diffSum += dx;
        }

        double diffMean =
            diffSum / (SAMPLES - 1);

        double diffVariance = 0;

        for (int i = 1; i < SAMPLES; i++) {

            double dx =
                (double)data[i][a] -
                data[i - 1][a];

            double d = dx - diffMean;

            diffVariance += d * d;
        }

        for (int i = 0; i < 50; i++) {
            firstHalf += data[i][a];
        }

        for (int i = 50; i < 100; i++) {
            secondHalf += data[i][a];
        }

        firstHalf /= 50.0;
        secondHalf /= 50.0;

        features[index++] =
            absSum / (SAMPLES - 1);

        features[index++] =
            sqrt(diffVariance / (SAMPLES - 1));

        features[index++] = firstHalf;
        features[index++] = secondHalf;

        features[index++] =
            secondHalf - firstHalf;
    }

    // ---------------------------------
    // 3. Magnitude 6 features
    // ---------------------------------

    for (int group = 0; group < 2; group++) {

        int base = group * 3;

        double magnitude[SAMPLES];

        double sum = 0;
        double maximum = 0;

        for (int i = 0; i < SAMPLES; i++) {

            double x = data[i][base];
            double y = data[i][base + 1];
            double z = data[i][base + 2];

            double m = sqrt(
                x * x + y * y + z * z
            );

            magnitude[i] = m;
            sum += m;

            if (m > maximum) {
                maximum = m;
            }
        }

        double mean = sum / SAMPLES;
        double variance = 0;

        for (int i = 0; i < SAMPLES; i++) {

            double d = magnitude[i] - mean;

            variance += d * d;
        }

        features[index++] = mean;

        features[index++] =
            sqrt(variance / SAMPLES);

        features[index++] = maximum;
    }

    // ---------------------------------
    // 4. Correlation 9 features
    // ---------------------------------

    const int pairs[9][2] = {
        {0, 1}, {0, 2}, {1, 2},
        {3, 4}, {3, 5}, {4, 5},
        {0, 3}, {1, 4}, {2, 5}
    };

    for (int p = 0; p < 9; p++) {

        int a = pairs[p][0];
        int b = pairs[p][1];

        if (stds[a] < 1e-8 ||
            stds[b] < 1e-8) {

            features[index++] = 0.0f;

        } else {

            double covariance = 0;

            for (int i = 0; i < SAMPLES; i++) {

                covariance +=
                    (data[i][a] - means[a]) *
                    (data[i][b] - means[b]);
            }

            covariance /= SAMPLES;

            double correlation =
                covariance /
                (stds[a] * stds[b]);

            if (correlation > 1.0)
                correlation = 1.0;

            if (correlation < -1.0)
                correlation = -1.0;

            features[index++] = correlation;
        }
    }
}

// =====================================
// Task 1: Sensor Task
// Priority 3
// =====================================

void sensorTask(void *parameter) {

    TickType_t lastWake = xTaskGetTickCount();

    sensors_event_t acc;
    sensors_event_t gyro;
    sensors_event_t temp;

    SensorData sample;

    while (true) {

        bool valid =
            mpu.getEvent(&acc, &gyro, &temp);

        sample.timestamp = millis();

        if (valid) {

            sample.value[0] = acc.acceleration.x;
            sample.value[1] = acc.acceleration.y;
            sample.value[2] = acc.acceleration.z;

            sample.value[3] = gyro.gyro.x;
            sample.value[4] = gyro.gyro.y;
            sample.value[5] = gyro.gyro.z;

            for (int i = 0; i < AXES; i++) {

                if (!isfinite(sample.value[i])) {
                    valid = false;
                }
            }
        }

        bool sent = false;

        if (valid) {

            sent = (
                xQueueSend(
                    sensorQueue,
                    &sample,
                    0
                ) == pdTRUE
            );
        }

        portENTER_CRITICAL(&statsMux);

        stats.sensorAttempts++;

        if (valid) {

            stats.sensorSamples++;

            if (!sent) {
                stats.droppedSamples++;
            }

        } else {

            stats.invalidSamples++;
        }

        portEXIT_CRITICAL(&statsMux);

        vTaskDelayUntil(
            &lastWake,
            pdMS_TO_TICKS(SAMPLE_MS)
        );
    }
}

// =====================================
// Task 2: Edge AI Task
// Priority 2
// =====================================

void aiTask(void *parameter) {

    static float window[SAMPLES][AXES];
    static float features[AI_FEATURES];

    SensorData sample;
    AIResult result;

    int count = 0;

    uint32_t previousTime = 0;
    bool hasPrevious = false;

    int stableGesture = 0;
    int candidateGesture = -1;
    int candidateCount = 0;

    while (true) {

        if (xQueueReceive(
            sensorQueue,
            &sample,
            portMAX_DELAY
        ) != pdTRUE) {

            continue;
        }

        // Check sample timing

        if (hasPrevious) {

            uint32_t dt =
                sample.timestamp - previousTime;

            if (dt < 15 || dt > 25) {

                count = 0;
                candidateCount = 0;
                candidateGesture = -1;

                portENTER_CRITICAL(&statsMux);

                stats.timingErrors++;

                portEXIT_CRITICAL(&statsMux);
            }
        }

        previousTime = sample.timestamp;
        hasPrevious = true;

        for (int a = 0; a < AXES; a++) {

            window[count][a] =
                sample.value[a];
        }

        count++;

        if (count < SAMPLES) {
            continue;
        }

        // Feature extraction

        int64_t t0 = esp_timer_get_time();

        extractFeatures(window, features);

        int64_t t1 = esp_timer_get_time();

        // Random Forest inference

        float confidence = 0;

        int prediction = predictGesture(
            features,
            &confidence
        );

        int64_t t2 = esp_timer_get_time();

        // Confidence filtering

        bool lowConfidence =
            confidence < CONFIDENCE_THRESHOLD;

        int filteredGesture = prediction;

        if (lowConfidence) {
            filteredGesture = 4;
        }

        // Gesture stabilization

        if (filteredGesture == candidateGesture) {

            if (candidateCount < STABLE_COUNT) {
                candidateCount++;
            }

        } else {

            candidateGesture = filteredGesture;
            candidateCount = 1;
        }

        if (candidateCount >= STABLE_COUNT) {

            stableGesture = candidateGesture;
        }

        // Prepare AI result

        result.rawGesture = prediction;
        result.gesture = stableGesture;
        result.confidence = confidence;

        result.featureTime =
            (uint32_t)(t1 - t0);

        result.inferenceTime =
            (uint32_t)(t2 - t1);

        // Update performance statistics

        portENTER_CRITICAL(&statsMux);

        stats.aiCount++;

        if (lowConfidence) {
            stats.lowConfidence++;
        }

        stats.featureTotal += result.featureTime;
        stats.inferenceTotal += result.inferenceTime;

        if (result.featureTime < stats.featureMin) {
            stats.featureMin = result.featureTime;
        }

        if (result.featureTime > stats.featureMax) {
            stats.featureMax = result.featureTime;
        }

        if (result.inferenceTime < stats.inferenceMin) {
            stats.inferenceMin = result.inferenceTime;
        }

        if (result.inferenceTime > stats.inferenceMax) {
            stats.inferenceMax = result.inferenceTime;
        }

        stats.gestureCount[stableGesture]++;

        portEXIT_CRITICAL(&statsMux);

        // Send result to LED task

        xQueueOverwrite(
            resultQueue,
            &result
        );

        // Real-time serial output

        Serial.printf(
            "Raw: %s | Output: %s"
            " | Conf: %.1f%%"
            " | Feature: %lu us"
            " | AI: %lu us\n",

            AI_LABELS[prediction],
            AI_LABELS[stableGesture],

            confidence * 100.0f,

            (unsigned long)result.featureTime,
            (unsigned long)result.inferenceTime
        );

        // Sliding window: 90% overlap

        memmove(
            window,
            window + STRIDE,
            (SAMPLES - STRIDE) *
            sizeof(window[0])
        );

        count = SAMPLES - STRIDE;
    }
}

// =====================================
// LED helper
// =====================================

void setLEDs(bool a, bool b, bool c) {

    digitalWrite(LED1, a ? HIGH : LOW);
    digitalWrite(LED2, b ? HIGH : LOW);
    digitalWrite(LED3, c ? HIGH : LOW);
}

// =====================================
// Task 3: LED Task
// Priority 1
// =====================================

void ledTask(void *parameter) {

    AIResult result;

    int gesture = 0;

    bool blink = false;
    bool receivedResult = false;

    uint32_t lastBlink = millis();
    uint32_t lastResult = millis();

    while (true) {

        if (xQueueReceive(
            resultQueue,
            &result,
            pdMS_TO_TICKS(20)
        ) == pdTRUE) {

            if (gesture != result.gesture) {

                blink = true;
                lastBlink = millis();
            }

            gesture = result.gesture;

            lastResult = millis();
            receivedResult = true;
        }

        // Turn off LEDs if AI data stops

        if (receivedResult &&
            millis() - lastResult > RESULT_TIMEOUT_MS) {

            gesture = 0;
        }

        switch (gesture) {

            case 0:

                setLEDs(false, false, false);
                break;

            case 1:

                setLEDs(true, false, false);
                break;

            case 2:

                setLEDs(false, true, false);
                break;

            case 3:

                setLEDs(false, false, true);
                break;

            case 4:
            default:

                if (millis() - lastBlink >= 200) {

                    lastBlink = millis();
                    blink = !blink;
                }

                setLEDs(blink, blink, blink);
                break;
        }
    }
}

// =====================================
// Task 4: Performance Monitor
// Priority 1
// Report every 10 seconds
// =====================================

void monitorTask(void *parameter) {

    TickType_t lastWake = xTaskGetTickCount();

    uint32_t previousTime = millis();

    uint32_t previousSamples = 0;
    uint32_t previousAI = 0;

    while (true) {

        vTaskDelayUntil(
            &lastWake,
            pdMS_TO_TICKS(REPORT_MS)
        );

        PerformanceStats snapshot;

        portENTER_CRITICAL(&statsMux);

        snapshot = stats;

        portEXIT_CRITICAL(&statsMux);

        uint32_t now = millis();

        float elapsed =
            (now - previousTime) / 1000.0f;

        float sampleRate = 0;
        float aiRate = 0;

        if (elapsed > 0) {

            sampleRate =
                (snapshot.sensorSamples -
                 previousSamples) / elapsed;

            aiRate =
                (snapshot.aiCount -
                 previousAI) / elapsed;
        }

        previousTime = now;

        previousSamples =
            snapshot.sensorSamples;

        previousAI =
            snapshot.aiCount;

        float dropRate = 0;
        float lowConfRate = 0;

        double avgFeature = 0;
        double avgInference = 0;

        if (snapshot.sensorSamples > 0) {

            dropRate =
                100.0f *
                snapshot.droppedSamples /
                snapshot.sensorSamples;
        }

        if (snapshot.aiCount > 0) {

            avgFeature =
                (double)snapshot.featureTotal /
                snapshot.aiCount;

            avgInference =
                (double)snapshot.inferenceTotal /
                snapshot.aiCount;

            lowConfRate =
                100.0f *
                snapshot.lowConfidence /
                snapshot.aiCount;
        }

        uint32_t featureMin =
            snapshot.aiCount > 0 ?
            snapshot.featureMin : 0;

        uint32_t inferenceMin =
            snapshot.aiCount > 0 ?
            snapshot.inferenceMin : 0;

        // Build one complete report

        char report[1800];

        snprintf(
            report,
            sizeof(report),

            "\n"
            "========================================\n"
            " V0.7 RTOS + EDGE AI PERFORMANCE\n"
            "========================================\n"

            "[Sensor Performance]\n"
            "Uptime          : %lu s\n"
            "Sample rate     : %.2f Hz\n"
            "Read attempts   : %lu\n"
            "Valid samples   : %lu\n"
            "Invalid samples : %lu\n"
            "Queue drops     : %lu\n"
            "Queue drop rate : %.3f%%\n"
            "Timing errors   : %lu\n"

            "\n[AI Performance]\n"
            "AI update rate  : %.2f Hz\n"
            "Predictions     : %lu\n"
            "Low confidence  : %.2f%%\n"
            "Feature avg     : %.2f us\n"
            "Feature min     : %lu us\n"
            "Feature max     : %lu us\n"
            "Inference avg   : %.2f us\n"
            "Inference min   : %lu us\n"
            "Inference max   : %lu us\n"
            "Compute avg     : %.2f ms\n"

            "\n[Memory Performance]\n"
            "Free heap       : %lu bytes\n"
            "Min free heap   : %lu bytes\n"
            "Sensor stack HWM: %lu\n"
            "AI stack HWM    : %lu\n"
            "LED stack HWM   : %lu\n"
            "Monitor HWM     : %lu\n"

            "\n[Gesture Distribution]\n"
            "Idle            : %lu\n"
            "Vertical        : %lu\n"
            "Horizontal      : %lu\n"
            "Circle          : %lu\n"
            "Unknown         : %lu\n"
            "========================================\n\n",

            (unsigned long)(now / 1000),

            sampleRate,

            (unsigned long)snapshot.sensorAttempts,
            (unsigned long)snapshot.sensorSamples,
            (unsigned long)snapshot.invalidSamples,
            (unsigned long)snapshot.droppedSamples,

            dropRate,

            (unsigned long)snapshot.timingErrors,

            aiRate,

            (unsigned long)snapshot.aiCount,

            lowConfRate,

            avgFeature,

            (unsigned long)featureMin,
            (unsigned long)snapshot.featureMax,

            avgInference,

            (unsigned long)inferenceMin,
            (unsigned long)snapshot.inferenceMax,

            (avgFeature + avgInference) / 1000.0,

            (unsigned long)ESP.getFreeHeap(),
            (unsigned long)ESP.getMinFreeHeap(),

            (unsigned long)uxTaskGetStackHighWaterMark(
                sensorHandle
            ),

            (unsigned long)uxTaskGetStackHighWaterMark(
                aiHandle
            ),

            (unsigned long)uxTaskGetStackHighWaterMark(
                ledHandle
            ),

            (unsigned long)uxTaskGetStackHighWaterMark(
                nullptr
            ),

            (unsigned long)snapshot.gestureCount[0],
            (unsigned long)snapshot.gestureCount[1],
            (unsigned long)snapshot.gestureCount[2],
            (unsigned long)snapshot.gestureCount[3],
            (unsigned long)snapshot.gestureCount[4]
        );

        Serial.print(report);
    }
}

// =====================================
// Setup
// =====================================

void setup() {

    Serial.begin(115200);

    delay(1000);

    pinMode(LED1, OUTPUT);
    pinMode(LED2, OUTPUT);
    pinMode(LED3, OUTPUT);

    setLEDs(false, false, false);

    Serial.println();
    Serial.println("================================");
    Serial.println("V0.7 FreeRTOS + Edge AI");
    Serial.println("Performance & Stability Mode");
    Serial.println("================================");

    Wire.begin(SDA_PIN, SCL_PIN);
    Wire.setClock(400000);

    if (!mpu.begin(0x68, &Wire) &&
        !mpu.begin(0x69, &Wire)) {

        Serial.println("MPU6050 FAILED");

        setLEDs(true, true, true);

        return;
    }

    mpu.setAccelerometerRange(
        MPU6050_RANGE_4_G
    );

    mpu.setGyroRange(
        MPU6050_RANGE_500_DEG
    );

    mpu.setFilterBandwidth(
        MPU6050_BAND_21_HZ
    );

    Serial.println("MPU6050 OK");

    Serial.printf(
        "AI Features: %d\n",
        AI_FEATURES
    );

    Serial.printf(
        "AI Trees: %d\n",
        AI_TREES
    );

    Serial.printf(
        "AI Nodes: %d\n",
        AI_NODES
    );

    Serial.println("Sample Rate: 50 Hz");
    Serial.println("Window: 100 samples");
    Serial.println("Stride: 10 samples");
    Serial.println("AI Update: 200 ms");
    Serial.println("Window Overlap: 90%");
    Serial.println("Confidence Threshold: 50%");
    Serial.println("Stable Count: 2");
    Serial.println("Performance Report: 10 s");

    // Create queues

    sensorQueue = xQueueCreate(
        64,
        sizeof(SensorData)
    );

    resultQueue = xQueueCreate(
        1,
        sizeof(AIResult)
    );

    if (sensorQueue == nullptr ||
        resultQueue == nullptr) {

        Serial.println("Queue creation FAILED");

        setLEDs(true, true, true);

        return;
    }

    // Create LED Task

    BaseType_t ledOK = xTaskCreate(
        ledTask,
        "LED",
        2048,
        nullptr,
        1,
        &ledHandle
    );

    // Create Edge AI Task

    BaseType_t aiOK = xTaskCreate(
        aiTask,
        "EdgeAI",
        8192,
        nullptr,
        2,
        &aiHandle
    );

    // Create Sensor Task

    BaseType_t sensorOK = xTaskCreate(
        sensorTask,
        "Sensor",
        4096,
        nullptr,
        3,
        &sensorHandle
    );

    if (sensorOK != pdPASS ||
        aiOK != pdPASS ||
        ledOK != pdPASS) {

        Serial.println("Task creation FAILED");

        if (sensorHandle != nullptr)
            vTaskDelete(sensorHandle);

        if (aiHandle != nullptr)
            vTaskDelete(aiHandle);

        if (ledHandle != nullptr)
            vTaskDelete(ledHandle);

        setLEDs(true, true, true);

        return;
    }

    // Create Performance Monitor Task

    BaseType_t monitorOK = xTaskCreate(
        monitorTask,
        "Monitor",
        6144,
        nullptr,
        1,
        &monitorHandle
    );

    if (monitorOK != pdPASS) {

        Serial.println("Monitor creation FAILED");
        Serial.println("AI remains active");

    } else {

        Serial.println("Performance Monitor OK");
    }

    Serial.println("Edge AI Ready!");
    Serial.println("================================");
}

// =====================================
// Arduino loop
// =====================================

void loop() {

    vTaskDelay(pdMS_TO_TICKS(1000));
}
