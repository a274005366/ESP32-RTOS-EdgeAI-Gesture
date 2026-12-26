
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include <esp_timer.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "gesture_model_fast.h"

using namespace FastAI;

// =====================================
// V0.12.1 Motion Beat Advanced Edition
// FreeRTOS LAB05 + LAB06 + Edge AI
// =====================================

// Hardware configuration

#define SDA_PIN 21
#define SCL_PIN 22

#define LED1 25
#define LED2 26
#define LED3 27

#define BUTTON_PIN 32

// AI configuration

#define SAMPLE_MS FastAI::AI_SAMPLE_MS
#define SAMPLES FastAI::AI_WINDOW
#define STRIDE FastAI::AI_STRIDE
#define AXES 6

#define CONFIDENCE_THRESHOLD 0.50f

#define REPORT_MS 10000
#define RESULT_TIMEOUT_MS 500

#define BUTTON_SAMPLE_MS 10
#define BUTTON_DEBOUNCE_MS 30

#define SENSOR_QUEUE_LENGTH 64

// =====================================
// FreeRTOS Experiment Configuration
// =====================================

// Core Mode:
// 0 = Free scheduling
// 1 = All application tasks on Core 1
// 2 = Dual core

#define RTOS_CORE_MODE 2

// Priority Mode:
// 0 = Original priority
// 1 = AI priority increased to 4

#define RTOS_PRIORITY_MODE 0

// Button Mode:
// 0 = Polling
// 1 = Interrupt + Binary Semaphore

#define RTOS_BUTTON_MODE 1

static_assert(
    RTOS_CORE_MODE >= 0 &&
    RTOS_CORE_MODE <= 2,
    "Invalid core mode"
);

static_assert(
    RTOS_PRIORITY_MODE == 0 ||
    RTOS_PRIORITY_MODE == 1,
    "Invalid priority mode"
);

static_assert(
    RTOS_BUTTON_MODE == 0 ||
    RTOS_BUTTON_MODE == 1,
    "Invalid button mode"
);

constexpr BaseType_t IO_CORE =
    RTOS_CORE_MODE == 0
        ? tskNO_AFFINITY
        : (RTOS_CORE_MODE == 1 ? 1 : 0);

constexpr BaseType_t AI_CORE =
    RTOS_CORE_MODE == 0
        ? tskNO_AFFINITY
        : 1;

constexpr UBaseType_t AI_PRIORITY =
    RTOS_PRIORITY_MODE ? 4 : 2;

static_assert(
    AI_FEATURES == 81,
    "Model must use 81 features"
);

static_assert(
    SAMPLES >= 2,
    "Invalid window size"
);

static_assert(
    STRIDE > 0 && STRIDE <= SAMPLES,
    "Invalid stride"
);

Adafruit_MPU6050 mpu;

// =====================================
// Data Structures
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
    uint32_t rawUnknown = 0;

    uint64_t featureTotal = 0;
    uint64_t inferenceTotal = 0;

    uint32_t featureMin = UINT32_MAX;
    uint32_t featureMax = 0;

    uint32_t inferenceMin = UINT32_MAX;
    uint32_t inferenceMax = 0;

    uint32_t gestureCount[5] = {0};

    uint32_t buttonPresses = 0;

    uint32_t queuePeak = 0;

    uint64_t mutexWaitTotal = 0;
    uint32_t mutexWaitMax = 0;
    uint32_t mutexCalls = 0;

    uint32_t semaphoreWakes = 0;
    uint32_t buttonPolls = 0;

    uint64_t jitterTotal = 0;
    uint32_t jitterMax = 0;
    uint32_t intervals = 0;
};

PerformanceStats stats;

// =====================================
// FreeRTOS Resources
// =====================================

portMUX_TYPE statsMux =
    portMUX_INITIALIZER_UNLOCKED;

QueueHandle_t sensorQueue = nullptr;
QueueHandle_t resultQueue = nullptr;

SemaphoreHandle_t serialMutex = nullptr;
SemaphoreHandle_t buttonSemaphore = nullptr;

TaskHandle_t sensorHandle = nullptr;
TaskHandle_t aiHandle = nullptr;
TaskHandle_t ledHandle = nullptr;
TaskHandle_t monitorHandle = nullptr;
TaskHandle_t buttonHandle = nullptr;

// =====================================
// GPIO Interrupt + Binary Semaphore
// =====================================

void IRAM_ATTR buttonISR() {

    if (buttonSemaphore == nullptr) {
        return;
    }

    BaseType_t higherPriorityTaskWoken = pdFALSE;

    xSemaphoreGiveFromISR(
        buttonSemaphore,
        &higherPriorityTaskWoken
    );

    if (higherPriorityTaskWoken == pdTRUE) {
        portYIELD_FROM_ISR();
    }
}


// =====================================
// Thread-safe Serial + Mutex Monitoring
// =====================================

void serialPrintSafe(const char *message) {

    if (serialMutex == nullptr) {
        Serial.print(message);
        return;
    }

    int64_t waitStart =
        esp_timer_get_time();

    if (
        xSemaphoreTake(
            serialMutex,
            portMAX_DELAY
        ) == pdTRUE
    ) {

        uint32_t waited =
            (uint32_t)(
                esp_timer_get_time() -
                waitStart
            );

        Serial.print(message);

        xSemaphoreGive(serialMutex);

        portENTER_CRITICAL(&statsMux);

        stats.mutexCalls++;
        stats.mutexWaitTotal += waited;

        if (waited > stats.mutexWaitMax) {
            stats.mutexWaitMax = waited;
        }

        portEXIT_CRITICAL(&statsMux);
    }
}

// =====================================
// Task Core Information
// =====================================

void printTaskCore(const char *name) {

    char message[100];

    snprintf(
        message,
        sizeof(message),
        "TASK_CORE,%s,%d,%u\n",
        name,
        (int)xPortGetCoreID(),
        (unsigned)uxTaskPriorityGet(nullptr)
    );

    serialPrintSafe(message);
}

// =====================================
// Feature Extraction
// Same 81 features as Python model
// =====================================

void extractFeatures(
    const float data[SAMPLES][AXES],
    float features[AI_FEATURES]
) {

    int index = 0;

    double means[AXES] = {0};
    double stds[AXES] = {0};

    // ---------------------------------
    // Basic features: 36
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

            double d =
                data[i][a] - mean;

            variance += d * d;
        }

        double sd =
            sqrt(variance / SAMPLES);

        means[a] = mean;
        stds[a] = sd;

        features[index++] = mean;
        features[index++] = sd;
        features[index++] = minimum;
        features[index++] = maximum;

        features[index++] =
            maximum - minimum;

        features[index++] =
            sqrt(sumSq / SAMPLES);
    }

    // ---------------------------------
    // Temporal features: 30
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

        for (int i = 0; i < SAMPLES / 2; i++) {
            firstHalf += data[i][a];
        }

        for (
            int i = SAMPLES / 2;
            i < SAMPLES;
            i++
        ) {
            secondHalf += data[i][a];
        }

        firstHalf /= (SAMPLES / 2);

        secondHalf /=
            (SAMPLES - SAMPLES / 2);

        features[index++] =
            absSum / (SAMPLES - 1);

        features[index++] =
            sqrt(
                diffVariance /
                (SAMPLES - 1)
            );

        features[index++] = firstHalf;
        features[index++] = secondHalf;

        features[index++] =
            secondHalf - firstHalf;
    }

    // ---------------------------------
    // Magnitude features: 6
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

            double m =
                sqrt(x*x + y*y + z*z);

            magnitude[i] = m;

            sum += m;

            if (m > maximum)
                maximum = m;
        }

        double mean = sum / SAMPLES;

        double variance = 0;

        for (int i = 0; i < SAMPLES; i++) {

            double d =
                magnitude[i] - mean;

            variance += d * d;
        }

        features[index++] = mean;

        features[index++] =
            sqrt(variance / SAMPLES);

        features[index++] = maximum;
    }

    // ---------------------------------
    // Correlation features: 9
    // ---------------------------------

    const int pairs[9][2] = {
        {0, 1},
        {0, 2},
        {1, 2},
        {3, 4},
        {3, 5},
        {4, 5},
        {0, 3},
        {1, 4},
        {2, 5}
    };

    for (int p = 0; p < 9; p++) {

        int a = pairs[p][0];
        int b = pairs[p][1];

        if (
            stds[a] < 1e-8 ||
            stds[b] < 1e-8
        ) {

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

            features[index++] =
                correlation;
        }
    }
}

// =====================================
// Task 1: Sensor Task
// Priority 3
// Producer
// =====================================

void sensorTask(void *parameter) {

    printTaskCore("sensor");

    TickType_t lastWake =
        xTaskGetTickCount();

    sensors_event_t acc;
    sensors_event_t gyro;
    sensors_event_t temp;

    SensorData sample;

    int64_t previousSampleUs = 0;

    while (true) {

        bool valid =
            mpu.getEvent(
                &acc,
                &gyro,
                &temp
            );

        int64_t currentSampleUs =
            esp_timer_get_time();

        sample.timestamp = millis();

        uint32_t jitter = 0;

        bool hasInterval =
            previousSampleUs != 0;

        if (hasInterval) {

            int64_t interval =
                currentSampleUs -
                previousSampleUs;

            int64_t expected =
                (int64_t)SAMPLE_MS * 1000;

            jitter =
                (uint32_t)llabs(
                    interval - expected
                );
        }

        previousSampleUs =
            currentSampleUs;

        if (valid) {

            sample.value[0] =
                acc.acceleration.x;

            sample.value[1] =
                acc.acceleration.y;

            sample.value[2] =
                acc.acceleration.z;

            sample.value[3] =
                gyro.gyro.x;

            sample.value[4] =
                gyro.gyro.y;

            sample.value[5] =
                gyro.gyro.z;

            for (int i = 0; i < AXES; i++) {

                if (!isfinite(sample.value[i])) {
                    valid = false;
                }
            }
        }

        bool sent = false;

        if (valid) {

            sent =
                xQueueSend(
                    sensorQueue,
                    &sample,
                    0
                ) == pdTRUE;
        }

        uint32_t queueDepth =
            uxQueueMessagesWaiting(
                sensorQueue
            );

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

        if (queueDepth > stats.queuePeak) {
            stats.queuePeak = queueDepth;
        }

        if (hasInterval) {

            stats.intervals++;
            stats.jitterTotal += jitter;

            if (jitter > stats.jitterMax) {
                stats.jitterMax = jitter;
            }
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
// Consumer
// Continuous Gesture Recognition
// =====================================

void aiTask(void *parameter) {

    printTaskCore("ai");

    static float window[SAMPLES][AXES];

    static float features[AI_FEATURES];

    SensorData sample;

    AIResult result;

    uint32_t predictionId = 0;

    int count = 0;

    uint32_t previousTime = 0;

    bool hasPrevious = false;

    char message[400];

    while (true) {

        if (
            xQueueReceive(
                sensorQueue,
                &sample,
                portMAX_DELAY
            ) != pdTRUE
        ) {
            continue;
        }

        // Sampling interval check

        if (hasPrevious) {

            uint32_t dt =
                sample.timestamp -
                previousTime;

            if (dt < 15 || dt > 25) {

                count = 0;

                serialPrintSafe(
                    "LIVE_RESET,TIMING_ERROR\n"
                );

                portENTER_CRITICAL(&statsMux);

                stats.timingErrors++;

                portEXIT_CRITICAL(&statsMux);
            }
        }

        previousTime = sample.timestamp;

        hasPrevious = true;

        // Fill sliding window

        for (int a = 0; a < AXES; a++) {

            window[count][a] =
                sample.value[a];
        }

        count++;

        if (count < SAMPLES)
            continue;

        // Feature extraction

        int64_t t0 =
            esp_timer_get_time();

        extractFeatures(
            window,
            features
        );

        int64_t t1 =
            esp_timer_get_time();

        // Random Forest inference

        float confidence = 0.0f;

        int prediction =
            FastAI::predictGesture(
                features,
                &confidence
            );

        int64_t t2 =
            esp_timer_get_time();

        uint32_t predictionTime =
            millis();

        predictionId++;

        if (
            prediction < 0 ||
            prediction > 4 ||
            !isfinite(confidence)
        ) {

            prediction = 4;
            confidence = 0.0f;
        }

        // Immediate confidence filtering

        bool lowConfidence =
            confidence <
            CONFIDENCE_THRESHOLD;

        int filteredGesture =
            lowConfidence ? 4 : prediction;

        result.rawGesture = prediction;

        result.gesture = filteredGesture;

        result.confidence = confidence;

        result.featureTime =
            (uint32_t)(t1 - t0);

        result.inferenceTime =
            (uint32_t)(t2 - t1);

        // Performance statistics

        portENTER_CRITICAL(&statsMux);

        stats.aiCount++;

        if (lowConfidence) {
            stats.lowConfidence++;
        }

        if (prediction == 4) {
            stats.rawUnknown++;
        }

        stats.featureTotal +=
            result.featureTime;

        stats.inferenceTotal +=
            result.inferenceTime;

        if (
            result.featureTime <
            stats.featureMin
        ) {
            stats.featureMin =
                result.featureTime;
        }

        if (
            result.featureTime >
            stats.featureMax
        ) {
            stats.featureMax =
                result.featureTime;
        }

        if (
            result.inferenceTime <
            stats.inferenceMin
        ) {
            stats.inferenceMin =
                result.inferenceTime;
        }

        if (
            result.inferenceTime >
            stats.inferenceMax
        ) {
            stats.inferenceMax =
                result.inferenceTime;
        }

        stats.gestureCount[
            filteredGesture
        ]++;

        portEXIT_CRITICAL(&statsMux);

        // Send latest result to LED Task

        xQueueOverwrite(
            resultQueue,
            &result
        );

        // Original Raw serial format

        snprintf(
            message,
            sizeof(message),

            "Raw: %s | Output: %s"
            " | Conf: %.1f%%"
            " | Feature: %lu us"
            " | AI: %lu us\n",

            AI_LABELS[prediction],

            AI_LABELS[filteredGesture],

            confidence * 100.0f,

            (unsigned long)
                result.featureTime,

            (unsigned long)
                result.inferenceTime
        );

        serialPrintSafe(message);

        // LIVE telemetry

        snprintf(
            message,
            sizeof(message),

            "LIVE,%lu,%lu,%lu,"
            "%s,%s,%.6f\n",

            (unsigned long)
                predictionId,

            (unsigned long)
                sample.timestamp,

            (unsigned long)
                predictionTime,

            AI_LABELS[prediction],

            AI_LABELS[filteredGesture],

            confidence
        );

        serialPrintSafe(message);

        // Compatible PRED telemetry

        snprintf(
            message,
            sizeof(message),

            "PRED,%lu,%lu,%lu,"
            "%s,%s,%.3f,0\n",

            (unsigned long)
                predictionId,

            (unsigned long)
                sample.timestamp,

            (unsigned long)
                predictionTime,

            AI_LABELS[prediction],

            AI_LABELS[filteredGesture],

            confidence
        );

        serialPrintSafe(message);

        // Sliding window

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
// LED Helper
// =====================================

void setLEDs(
    bool a,
    bool b,
    bool c
) {

    digitalWrite(
        LED1,
        a ? HIGH : LOW
    );

    digitalWrite(
        LED2,
        b ? HIGH : LOW
    );

    digitalWrite(
        LED3,
        c ? HIGH : LOW
    );
}

// =====================================
// Task 3: LED Task
// Priority 1
// =====================================

void ledTask(void *parameter) {

    printTaskCore("led");

    AIResult result;

    int gesture = 0;

    bool blink = false;

    bool receivedResult = false;

    uint32_t lastBlink = millis();

    uint32_t lastResult = millis();

    while (true) {

        if (
            xQueueReceive(
                resultQueue,
                &result,
                pdMS_TO_TICKS(20)
            ) == pdTRUE
        ) {

            if (gesture != result.gesture) {

                blink = true;

                lastBlink = millis();
            }

            gesture = result.gesture;

            lastResult = millis();

            receivedResult = true;
        }

        if (
            receivedResult &&
            millis() - lastResult >
                RESULT_TIMEOUT_MS
        ) {

            gesture = 0;
        }

        switch (gesture) {

            case 0:

                setLEDs(
                    false,
                    false,
                    false
                );

                break;

            case 1:

                setLEDs(
                    true,
                    false,
                    false
                );

                break;

            case 2:

                setLEDs(
                    false,
                    true,
                    false
                );

                break;

            case 3:

                setLEDs(
                    false,
                    false,
                    true
                );

                break;

            case 4:

            default:

                if (
                    millis() - lastBlink
                    >= 200
                ) {

                    lastBlink = millis();

                    blink = !blink;
                }

                setLEDs(
                    blink,
                    blink,
                    blink
                );

                break;
        }
    }
}

// =====================================
// Task 4: Performance Monitor
// Priority 1
// =====================================

void monitorTask(void *parameter) {

    printTaskCore("monitor");

    TickType_t lastWake =
        xTaskGetTickCount();

    uint32_t previousTime = millis();

    uint32_t previousSamples = 0;

    uint32_t previousAI = 0;

    while (true) {

        vTaskDelayUntil(
            &lastWake,
            pdMS_TO_TICKS(REPORT_MS)
        );

        PerformanceStats p;

        portENTER_CRITICAL(&statsMux);

        p = stats;

        portEXIT_CRITICAL(&statsMux);

        uint32_t now = millis();

        double dt =
            (now - previousTime) /
            1000.0;

        double n =
            p.aiCount ? p.aiCount : 1;

        double sampleRate = 0;

        double aiRate = 0;

        if (dt > 0) {

            sampleRate =
                (p.sensorSamples -
                 previousSamples) / dt;

            aiRate =
                (p.aiCount -
                 previousAI) / dt;
        }

        double avgFeature =
            p.featureTotal / n;

        double avgInference =
            p.inferenceTotal / n;

        double avgCompute =
            (avgFeature + avgInference)
            / 1000.0;

        double lowConfidenceRate =
            100.0 * p.lowConfidence / n;

        double rawUnknownRate =
            100.0 * p.rawUnknown / n;

        double outputUnknownRate =
            100.0 * p.gestureCount[4] / n;

        double dropRate =
            p.sensorSamples
            ? 100.0 *
              p.droppedSamples /
              p.sensorSamples
            : 0.0;

        double mutexAverage =
            p.mutexCalls
            ? (double)p.mutexWaitTotal /
              p.mutexCalls
            : 0.0;

        double jitterAverage =
            p.intervals
            ? (double)p.jitterTotal /
              p.intervals
            : 0.0;

        uint32_t queueDepth =
            uxQueueMessagesWaiting(
                sensorQueue
            );

        uint32_t featureMin =
            p.aiCount ? p.featureMin : 0;

        uint32_t inferenceMin =
            p.aiCount ? p.inferenceMin : 0;

        char report[3000];

        snprintf(
            report,
            sizeof(report),

            "\n"
            "========================================\n"
            " [V0.12.1 FREERTOS ADVANCED]\n"
            "========================================\n"

            "[RTOS Configuration]\n"

            "Core mode       : %d\n"
            "Priority mode   : %d\n"
            "Button mode     : %d\n"
            "Sensor priority : 3\n"
            "AI priority     : %u\n"

            "\n[Sensor Performance]\n"

            "Uptime          : %lu s\n"
            "Sample rate     : %.2f Hz\n"
            "Read attempts   : %lu\n"
            "Valid samples   : %lu\n"
            "Invalid samples : %lu\n"
            "Timing errors   : %lu\n"
            "Jitter avg      : %.2f us\n"
            "Jitter max      : %lu us\n"

            "\n[Queue Performance]\n"

            "Queue capacity  : %d\n"
            "Queue depth     : %lu\n"
            "Queue peak      : %lu\n"
            "Queue drops     : %lu\n"
            "Queue drop rate : %.3f%%\n"

            "\n[AI Performance]\n"

            "Window samples  : %d\n"
            "Window duration : %d ms\n"
            "AI update rate  : %.2f Hz\n"
            "Predictions     : %lu\n"
            "Low confidence  : %.2f%%\n"
            "Raw Unknown     : %.2f%%\n"
            "Output Unknown  : %.2f%%\n"

            "Feature avg     : %.2f us\n"
            "Feature min     : %lu us\n"
            "Feature max     : %lu us\n"

            "Inference avg   : %.2f us\n"
            "Inference min   : %lu us\n"
            "Inference max   : %lu us\n"

            "Compute avg     : %.2f ms\n"

            "\n[Mutex Performance]\n"

            "Mutex calls     : %lu\n"
            "Mutex wait avg  : %.2f us\n"
            "Mutex wait max  : %lu us\n"

            "\n[Semaphore Performance]\n"

            "Semaphore wakes : %lu\n"
            "Button polls    : %lu\n"
            "Button presses  : %lu\n"

            "\n[Memory Performance]\n"

            "Free heap       : %lu bytes\n"
            "Min free heap   : %lu bytes\n"

            "Sensor stack HWM: %lu\n"
            "AI stack HWM    : %lu\n"
            "LED stack HWM   : %lu\n"
            "Monitor HWM     : %lu\n"
            "Button HWM      : %lu\n"

            "\n[Gesture Distribution]\n"

            "Idle            : %lu\n"
            "Vertical        : %lu\n"
            "Horizontal      : %lu\n"
            "Circle          : %lu\n"
            "Unknown         : %lu\n"

            "\n[Motion Beat]\n"

            "Continuous AI   : ENABLED\n"
            "Motion lock     : DISABLED\n"
            "FSM rearm       : DISABLED\n"

            "========================================\n\n",

            RTOS_CORE_MODE,

            RTOS_PRIORITY_MODE,

            RTOS_BUTTON_MODE,

            (unsigned)AI_PRIORITY,

            (unsigned long)(now / 1000),

            sampleRate,

            (unsigned long)p.sensorAttempts,

            (unsigned long)p.sensorSamples,

            (unsigned long)p.invalidSamples,

            (unsigned long)p.timingErrors,

            jitterAverage,

            (unsigned long)p.jitterMax,

            SENSOR_QUEUE_LENGTH,

            (unsigned long)queueDepth,

            (unsigned long)p.queuePeak,

            (unsigned long)p.droppedSamples,

            dropRate,

            (int)SAMPLES,

            (int)(SAMPLES * SAMPLE_MS),

            aiRate,

            (unsigned long)p.aiCount,

            lowConfidenceRate,

            rawUnknownRate,

            outputUnknownRate,

            avgFeature,

            (unsigned long)featureMin,

            (unsigned long)p.featureMax,

            avgInference,

            (unsigned long)inferenceMin,

            (unsigned long)p.inferenceMax,

            avgCompute,

            (unsigned long)p.mutexCalls,

            mutexAverage,

            (unsigned long)p.mutexWaitMax,

            (unsigned long)p.semaphoreWakes,

            (unsigned long)p.buttonPolls,

            (unsigned long)p.buttonPresses,

            (unsigned long)ESP.getFreeHeap(),

            (unsigned long)ESP.getMinFreeHeap(),

            (unsigned long)
                uxTaskGetStackHighWaterMark(
                    sensorHandle
                ),

            (unsigned long)
                uxTaskGetStackHighWaterMark(
                    aiHandle
                ),

            (unsigned long)
                uxTaskGetStackHighWaterMark(
                    ledHandle
                ),

            (unsigned long)
                uxTaskGetStackHighWaterMark(
                    nullptr
                ),

            buttonHandle
            ? (unsigned long)
                uxTaskGetStackHighWaterMark(
                    buttonHandle
                )
            : 0UL,

            (unsigned long)p.gestureCount[0],

            (unsigned long)p.gestureCount[1],

            (unsigned long)p.gestureCount[2],

            (unsigned long)p.gestureCount[3],

            (unsigned long)p.gestureCount[4]
        );

        previousTime = now;

        previousSamples =
            p.sensorSamples;

        previousAI =
            p.aiCount;

        serialPrintSafe(report);

        // ---------------------------------
        // Benchmark CSV telemetry
        // ---------------------------------

        char bench[512];

        snprintf(
            bench,
            sizeof(bench),

            "RTOS,%lu,%d,%d,%d,"
            "%.3f,%.3f,%.3f,%.3f,"
            "%lu,%lu,%u,%lu,"
            "%.3f,%lu,%lu,%lu,"
            "%lu,%lu,%lu\n",

            (unsigned long)now,

            RTOS_CORE_MODE,

            RTOS_PRIORITY_MODE,

            RTOS_BUTTON_MODE,

            sampleRate,

            aiRate,

            avgFeature,

            avgInference,

            (unsigned long)p.droppedSamples,

            (unsigned long)p.timingErrors,

            (unsigned)queueDepth,

            (unsigned long)p.queuePeak,

            mutexAverage,

            (unsigned long)p.mutexWaitMax,

            (unsigned long)p.semaphoreWakes,

            (unsigned long)p.buttonPolls,

            (unsigned long)p.buttonPresses,

            (unsigned long)ESP.getFreeHeap(),

            (unsigned long)p.jitterMax
        );

        serialPrintSafe(bench);

        snprintf(
            bench,
            sizeof(bench),

            "JITTER,%lu,%.3f,%lu\n",

            (unsigned long)now,

            jitterAverage,

            (unsigned long)p.jitterMax
        );

        serialPrintSafe(bench);
    }
}

// =====================================
// Task 5: Physical Button
// Priority 2
// Polling or Binary Semaphore
// =====================================

void buttonTask(void *parameter) {

    printTaskCore("button");

    uint32_t eventId = 0;

    char message[160];

#if RTOS_BUTTON_MODE == 0

    TickType_t lastWake = xTaskGetTickCount();

    int stableState = digitalRead(BUTTON_PIN);
    int candidate = stableState;

    uint32_t changed = millis();

#endif

    while (true) {

#if RTOS_BUTTON_MODE == 1

        // Wait for button interrupt

        if (
            xSemaphoreTake(
                buttonSemaphore,
                portMAX_DELAY
            ) != pdTRUE
        ) {
            continue;
        }

        portENTER_CRITICAL(&statsMux);

        stats.semaphoreWakes++;

        portEXIT_CRITICAL(&statsMux);

        serialPrintSafe("BUTTON_ISR,WAKE\n");

        // Press debounce

        vTaskDelay(
            pdMS_TO_TICKS(BUTTON_DEBOUNCE_MS)
        );

        if (digitalRead(BUTTON_PIN) != LOW) {

            serialPrintSafe(
                "BUTTON_DEBUG,REJECTED\n"
            );

            continue;
        }

#else

        // Polling mode

        vTaskDelayUntil(
            &lastWake,
            pdMS_TO_TICKS(BUTTON_SAMPLE_MS)
        );

        int raw = digitalRead(BUTTON_PIN);

        portENTER_CRITICAL(&statsMux);

        stats.buttonPolls++;

        portEXIT_CRITICAL(&statsMux);

        if (raw != candidate) {

            candidate = raw;

            changed = millis();
        }

        if (
            millis() - changed <
            BUTTON_DEBOUNCE_MS
        ) {
            continue;
        }

        if (raw == stableState) {
            continue;
        }

        stableState = raw;

        if (raw != LOW) {
            continue;
        }

#endif

        // Valid button press

        eventId++;

        portENTER_CRITICAL(&statsMux);

        stats.buttonPresses++;

        portEXIT_CRITICAL(&statsMux);

        snprintf(
            message,
            sizeof(message),
            "BUTTON,PAUSE_TOGGLE,%lu,%lu\n",
            (unsigned long)eventId,
            (unsigned long)millis()
        );

        serialPrintSafe(message);

#if RTOS_BUTTON_MODE == 1

        // Wait for stable release

        uint32_t releasedAt = millis();

        while (true) {

            if (digitalRead(BUTTON_PIN) == LOW) {

                releasedAt = millis();

            } else if (
                millis() - releasedAt >=
                BUTTON_DEBOUNCE_MS
            ) {

                break;
            }

            vTaskDelay(pdMS_TO_TICKS(5));
        }

        // Clear pending bounce notification

        xSemaphoreTake(
            buttonSemaphore,
            0
        );

        // Reconcile a new press during rearm

        if (digitalRead(BUTTON_PIN) == LOW) {

            xSemaphoreGive(buttonSemaphore);
        }

        serialPrintSafe(
            "BUTTON_DEBUG,REARMED\n"
        );

#endif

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

    pinMode(
        BUTTON_PIN,
        INPUT_PULLUP
    );

    setLEDs(
        false,
        false,
        false
    );

    Serial.println();

    Serial.println(
        "================================"
    );

    Serial.println(
        "V0.12.1 Motion Beat Advanced"
    );

    Serial.println(
        "FreeRTOS LAB05 + LAB06"
    );

    Serial.println(
        "Continuous Gesture Recognition"
    );

    Serial.println(
        "================================"
    );

    // ---------------------------------
    // MPU6050 Initialization
    // ---------------------------------

    Wire.begin(
        SDA_PIN,
        SCL_PIN
    );

    Wire.setClock(400000);

    if (
        !mpu.begin(0x68, &Wire) &&
        !mpu.begin(0x69, &Wire)
    ) {

        Serial.println(
            "MPU6050 FAILED"
        );

        setLEDs(
            true,
            true,
            true
        );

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

    // ---------------------------------
    // AI Model Information
    // ---------------------------------

    Serial.printf(
        "AI Features: %d\n",
        (int)AI_FEATURES
    );

    Serial.printf(
        "AI Trees: %d\n",
        (int)AI_TREES
    );

    Serial.printf(
        "AI Nodes: %d\n",
        (int)AI_NODES
    );

    Serial.printf(
        "Sample Rate: %.2f Hz\n",
        1000.0 / SAMPLE_MS
    );

    Serial.printf(
        "Window: %d samples\n",
        (int)SAMPLES
    );

    Serial.printf(
        "Window Duration: %d ms\n",
        (int)(SAMPLES * SAMPLE_MS)
    );

    Serial.printf(
        "Stride: %d samples\n",
        (int)STRIDE
    );

    Serial.printf(
        "AI Update: %d ms\n",
        (int)(STRIDE * SAMPLE_MS)
    );

    Serial.printf(
        "Window Overlap: %.2f%%\n",
        100.0 *
        (SAMPLES - STRIDE) /
        SAMPLES
    );

    Serial.println(
        "LED Confidence: 50%"
    );

    Serial.println(
        "LED Stable Count: 1"
    );

    Serial.println(
        "Continuous recognition: ENABLED"
    );

    Serial.println(
        "Motion lock: DISABLED"
    );

    Serial.println(
        "FSM rearm: DISABLED"
    );

    Serial.println(
        "Physical Button: GPIO32"
    );

    Serial.println(
        "Button Debounce: 30 ms"
    );

    // ---------------------------------
    // FreeRTOS Configuration
    // ---------------------------------

    Serial.println();

    Serial.println(
        "[FreeRTOS Configuration]"
    );

    Serial.printf(
        "Core Mode: %d\n",
        RTOS_CORE_MODE
    );

    Serial.printf(
        "Priority Mode: %d\n",
        RTOS_PRIORITY_MODE
    );

    Serial.printf(
        "Button Mode: %d\n",
        RTOS_BUTTON_MODE
    );

    Serial.printf(
        "IO Core: %d\n",
        (int)IO_CORE
    );

    Serial.printf(
        "AI Core: %d\n",
        (int)AI_CORE
    );

    Serial.printf(
        "AI Priority: %u\n",
        (unsigned)AI_PRIORITY
    );

    // ---------------------------------
    // Create Queues
    // ---------------------------------

    sensorQueue =
        xQueueCreate(
            SENSOR_QUEUE_LENGTH,
            sizeof(SensorData)
        );

    resultQueue =
        xQueueCreate(
            1,
            sizeof(AIResult)
        );

    // ---------------------------------
    // Create Mutex
    // ---------------------------------

    serialMutex =
        xSemaphoreCreateMutex();

    // ---------------------------------
    // Create Binary Semaphore
    // ---------------------------------

#if RTOS_BUTTON_MODE == 1

    buttonSemaphore =
        xSemaphoreCreateBinary();

#endif

    if (
        sensorQueue == nullptr ||
        resultQueue == nullptr ||
        serialMutex == nullptr ||
        (
            RTOS_BUTTON_MODE == 1 &&
            buttonSemaphore == nullptr
        )
    ) {

        Serial.println(
            "RTOS resource creation FAILED"
        );

        setLEDs(
            true,
            true,
            true
        );

        return;
    }

    Serial.println("Sensor Queue OK");
    Serial.println("Result Queue OK");
    Serial.println("Serial Mutex OK");

#if RTOS_BUTTON_MODE == 1

    Serial.println(
        "Binary Semaphore OK"
    );

#endif

    // ---------------------------------
    // Create LED Task
    // ---------------------------------

    BaseType_t ledOK =
        xTaskCreatePinnedToCore(
            ledTask,
            "LED",
            2048,
            nullptr,
            1,
            &ledHandle,
            AI_CORE
        );

    // ---------------------------------
    // Create AI Task
    // ---------------------------------

    BaseType_t aiOK =
        xTaskCreatePinnedToCore(
            aiTask,
            "EdgeAI",
            8192,
            nullptr,
            AI_PRIORITY,
            &aiHandle,
            AI_CORE
        );

    // ---------------------------------
    // Create Sensor Task
    // ---------------------------------

    BaseType_t sensorOK =
        xTaskCreatePinnedToCore(
            sensorTask,
            "Sensor",
            4096,
            nullptr,
            3,
            &sensorHandle,
            IO_CORE
        );

    if (
        sensorOK != pdPASS ||
        aiOK != pdPASS ||
        ledOK != pdPASS
    ) {

        serialPrintSafe(
            "Core task creation FAILED\n"
        );

        if (sensorHandle) {
            vTaskDelete(sensorHandle);
        }

        if (aiHandle) {
            vTaskDelete(aiHandle);
        }

        if (ledHandle) {
            vTaskDelete(ledHandle);
        }

        setLEDs(
            true,
            true,
            true
        );

        return;
    }

    // ---------------------------------
    // Create Button Task
    // ---------------------------------

    BaseType_t buttonOK =
        xTaskCreatePinnedToCore(
            buttonTask,
            "Button",
            3072,
            nullptr,
            2,
            &buttonHandle,
            IO_CORE
        );

    if (buttonOK == pdPASS) {

#if RTOS_BUTTON_MODE == 1

        attachInterrupt(digitalPinToInterrupt(BUTTON_PIN), buttonISR, FALLING);

        // No initial semaphore notification

        serialPrintSafe(
            "Button Interrupt OK\n"
        );

        serialPrintSafe(
            "Button Semaphore OK\n"
        );

#else

        serialPrintSafe(
            "Button Polling OK\n"
        );

#endif

        serialPrintSafe(
            "Button Task OK (GPIO32)\n"
        );

    } else {

        serialPrintSafe(
            "Button Task FAILED\n"
        );
    }

    // ---------------------------------
    // Create Monitor Task
    // ---------------------------------

    BaseType_t monitorOK =
        xTaskCreatePinnedToCore(
            monitorTask,
            "Monitor",
            6144,
            nullptr,
            1,
            &monitorHandle,
            IO_CORE
        );

    if (monitorOK == pdPASS) {

        serialPrintSafe(
            "Performance Monitor OK\n"
        );

    } else {

        serialPrintSafe(
            "Performance Monitor FAILED\n"
        );
    }

    serialPrintSafe(
        "Continuous AI Ready!\n"
    );

    serialPrintSafe(
        "FREERTOS_ADVANCED,READY,V0.12.1\n"
    );

    // Keep original game compatibility

    serialPrintSafe(
        "SYSTEM,READY,V0.11.2\n"
    );

    serialPrintSafe(
        "================================\n"
    );
}

// =====================================
// Arduino Loop
// =====================================

void loop() {

    vTaskDelay(
        pdMS_TO_TICKS(1000)
    );
}
