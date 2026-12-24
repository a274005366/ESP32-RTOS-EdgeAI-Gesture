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
#include <string.h>
#include "gesture_model_fast.h"

using namespace FastAI;

// =====================================
// V0.11.2 Motion Beat
// Continuous Gesture Recognition
// FreeRTOS + Edge AI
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

static_assert(AI_FEATURES == 81,
              "Model must use 81 features");

static_assert(SAMPLES >= 2,
              "Invalid window size");

static_assert(STRIDE > 0 && STRIDE <= SAMPLES,
              "Invalid stride");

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
    uint32_t rawUnknown = 0;

    uint64_t featureTotal = 0;
    uint64_t inferenceTotal = 0;

    uint32_t featureMin = UINT32_MAX;
    uint32_t featureMax = 0;

    uint32_t inferenceMin = UINT32_MAX;
    uint32_t inferenceMax = 0;

    uint32_t gestureCount[5] = {0};

    uint32_t buttonPresses = 0;
};

PerformanceStats stats;

portMUX_TYPE statsMux =
    portMUX_INITIALIZER_UNLOCKED;

QueueHandle_t sensorQueue = nullptr;
QueueHandle_t resultQueue = nullptr;

SemaphoreHandle_t serialMutex = nullptr;

TaskHandle_t sensorHandle = nullptr;
TaskHandle_t aiHandle = nullptr;
TaskHandle_t ledHandle = nullptr;
TaskHandle_t monitorHandle = nullptr;
TaskHandle_t buttonHandle = nullptr;

// =====================================
// Thread-safe Serial
// =====================================

void serialPrintSafe(const char *message) {

    if (serialMutex == nullptr) {
        Serial.print(message);
        return;
    }

    if (xSemaphoreTake(
        serialMutex,
        portMAX_DELAY
    ) == pdTRUE) {

        Serial.print(message);

        xSemaphoreGive(serialMutex);
    }
}

// =====================================
// Feature extraction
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

            double d = data[i][a] - mean;

            variance += d * d;
        }

        double sd = sqrt(
            variance / SAMPLES
        );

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

        // Dynamic half-window size

        for (int i = 0;
             i < SAMPLES / 2;
             i++) {

            firstHalf += data[i][a];
        }

        for (int i = SAMPLES / 2;
             i < SAMPLES;
             i++) {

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

    for (int group = 0;
         group < 2;
         group++) {

        int base = group * 3;

        double magnitude[SAMPLES];

        double sum = 0;
        double maximum = 0;

        for (int i = 0; i < SAMPLES; i++) {

            double x = data[i][base];

            double y = data[i][base + 1];

            double z = data[i][base + 2];

            double m = sqrt(
                x * x +
                y * y +
                z * z
            );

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

            for (int i = 0;
                 i < SAMPLES;
                 i++) {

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
// =====================================

void sensorTask(void *parameter) {

    TickType_t lastWake =
        xTaskGetTickCount();

    sensors_event_t acc;
    sensors_event_t gyro;
    sensors_event_t temp;

    SensorData sample;

    while (true) {

        bool valid = mpu.getEvent(
            &acc,
            &gyro,
            &temp
        );

        sample.timestamp = millis();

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

            for (int i = 0;
                 i < AXES;
                 i++) {

                if (!isfinite(
                    sample.value[i]
                )) {

                    valid = false;
                }
            }
        }

        bool sent = false;

        if (valid) {

            sent = xQueueSend(
                sensorQueue,
                &sample,
                0
            ) == pdTRUE;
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
// Continuous Gesture Recognition
// =====================================

void aiTask(void *parameter) {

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

        if (xQueueReceive(
            sensorQueue,
            &sample,
            portMAX_DELAY
        ) != pdTRUE) {

            continue;
        }

        // ---------------------------------
        // Check sampling interval
        // ---------------------------------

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

        // ---------------------------------
        // Fill sliding window
        // ---------------------------------

        for (int a = 0; a < AXES; a++) {

            window[count][a] =
                sample.value[a];
        }

        count++;

        if (count < SAMPLES)
            continue;

        // ---------------------------------
        // Feature extraction
        // ---------------------------------

        int64_t t0 = esp_timer_get_time();

        extractFeatures(
            window,
            features
        );

        int64_t t1 = esp_timer_get_time();

        // ---------------------------------
        // Random Forest inference
        // ---------------------------------

        float confidence = 0.0f;

        int prediction =

            FastAI::predictGesture(
                features,
                &confidence
            );

        int64_t t2 = esp_timer_get_time();

        uint32_t predictionTime = millis();

        predictionId++;

        if (
            prediction < 0 ||
            prediction > 4 ||
            !isfinite(confidence)
        ) {

            prediction = 4;

            confidence = 0.0f;
        }

        // ---------------------------------
        // Immediate confidence filtering
        // No FSM
        // No motion lock
        // No rearm requirement
        // ---------------------------------

        bool lowConfidence =

            confidence < CONFIDENCE_THRESHOLD;

        int filteredGesture =

            lowConfidence ? 4 : prediction;

        result.rawGesture = prediction;

        result.gesture = filteredGesture;

        result.confidence = confidence;

        result.featureTime =

            (uint32_t)(t1 - t0);

        result.inferenceTime =

            (uint32_t)(t2 - t1);

        // ---------------------------------
        // Performance statistics
        // ---------------------------------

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

        // ---------------------------------
        // Send latest result to LED
        // ---------------------------------

        xQueueOverwrite(
            resultQueue,
            &result
        );

        // ---------------------------------
        // Original Raw serial format
        // Compatible with previous game
        // ---------------------------------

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

        // ---------------------------------
        // New LIVE telemetry
        //
        // LIVE,id,sample_ms,prediction_ms,
        // raw,output,confidence
        // ---------------------------------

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

        // ---------------------------------
        // Compatible PRED telemetry
        //
        // ID = prediction sequence
        // Last field = placeholder
        // ---------------------------------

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

        // ---------------------------------
        // Sliding window
        //
        // W30:
        // Window = 30 samples
        // Stride = 5 samples
        // Overlap = 83.33%
        // ---------------------------------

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

        // Turn LEDs off if data is stale

        if (

            receivedResult &&

            millis() - lastResult >

            RESULT_TIMEOUT_MS

        ) {

            gesture = 0;
        }

        switch (gesture) {

            // Idle

            case 0:

                setLEDs(
                    false,
                    false,
                    false
                );

                break;

            // Vertical

            case 1:

                setLEDs(
                    true,
                    false,
                    false
                );

                break;

            // Horizontal

            case 2:

                setLEDs(
                    false,
                    true,
                    false
                );

                break;

            // Circle

            case 3:

                setLEDs(
                    false,
                    false,
                    true
                );

                break;

            // Unknown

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

            p.aiCount ?

            p.aiCount : 1;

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

        double dropRate = 0;

        if (p.sensorSamples > 0) {

            dropRate =

                100.0 *

                p.droppedSamples /

                p.sensorSamples;
        }

        uint32_t featureMin =

            p.aiCount ?

            p.featureMin : 0;

        uint32_t inferenceMin =

            p.aiCount ?

            p.inferenceMin : 0;

        char report[2200];

        snprintf(

            report,

            sizeof(report),

            "\n"
            "========================================\n"
            " [V0.11.2 PERFORMANCE]\n"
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

            "Button presses  : %lu\n"
            "Continuous AI   : ENABLED\n"
            "Motion lock     : DISABLED\n"
            "FSM rearm       : DISABLED\n"

            "========================================\n\n",

            (unsigned long)(now / 1000),

            sampleRate,

            (unsigned long)
                p.sensorAttempts,

            (unsigned long)
                p.sensorSamples,

            (unsigned long)
                p.invalidSamples,

            (unsigned long)
                p.droppedSamples,

            dropRate,

            (unsigned long)
                p.timingErrors,

            SAMPLES,

            SAMPLES * SAMPLE_MS,

            aiRate,

            (unsigned long)
                p.aiCount,

            lowConfidenceRate,

            rawUnknownRate,

            outputUnknownRate,

            avgFeature,

            (unsigned long)
                featureMin,

            (unsigned long)
                p.featureMax,

            avgInference,

            (unsigned long)
                inferenceMin,

            (unsigned long)
                p.inferenceMax,

            avgCompute,

            (unsigned long)
                ESP.getFreeHeap(),

            (unsigned long)
                ESP.getMinFreeHeap(),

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

            buttonHandle ?

                (unsigned long)
                    uxTaskGetStackHighWaterMark(
                        buttonHandle
                    )

                : 0UL,

            (unsigned long)
                p.gestureCount[0],

            (unsigned long)
                p.gestureCount[1],

            (unsigned long)
                p.gestureCount[2],

            (unsigned long)
                p.gestureCount[3],

            (unsigned long)
                p.gestureCount[4],

            (unsigned long)
                p.buttonPresses
        );

        previousTime = now;

        previousSamples = p.sensorSamples;

        previousAI = p.aiCount;

        serialPrintSafe(report);
    }
}

// =====================================
// Task 5: Physical Button
// Priority 2
// =====================================

void buttonTask(void *parameter) {

    TickType_t lastWake =
        xTaskGetTickCount();

    int lastRawState =

        digitalRead(BUTTON_PIN);

    int stableState = lastRawState;

    uint32_t lastChangeTime = millis();

    uint32_t buttonEventId = 0;

    char message[160];

    while (true) {

        uint32_t now = millis();

        int rawState =

            digitalRead(BUTTON_PIN);

        if (rawState != lastRawState) {

            lastRawState = rawState;

            lastChangeTime = now;
        }

        if (

            rawState != stableState &&

            now - lastChangeTime >=

            BUTTON_DEBOUNCE_MS

        ) {

            stableState = rawState;

            if (stableState == LOW) {

                buttonEventId++;

                portENTER_CRITICAL(&statsMux);

                stats.buttonPresses++;

                portEXIT_CRITICAL(&statsMux);

                snprintf(

                    message,

                    sizeof(message),

                    "BUTTON,PAUSE_TOGGLE,"
                    "%lu,%lu\n",

                    (unsigned long)
                        buttonEventId,

                    (unsigned long)
                        now
                );

                serialPrintSafe(message);
            }
        }

        vTaskDelayUntil(

            &lastWake,

            pdMS_TO_TICKS(
                BUTTON_SAMPLE_MS
            )
        );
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
        "V0.11.2 Motion Beat"
    );

    Serial.println(
        "FreeRTOS + Edge AI"
    );

    Serial.println(
        "Continuous Gesture Recognition"
    );

    Serial.println(
        "================================"
    );

    // ---------------------------------
    // Initialize MPU6050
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

    Serial.println(
        "MPU6050 OK"
    );

    // ---------------------------------
    // AI model information
    // ---------------------------------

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

    Serial.printf(

        "Sample Rate: %.2f Hz\n",

        1000.0 / SAMPLE_MS
    );

    Serial.printf(

        "Window: %d samples\n",

        SAMPLES
    );

    Serial.printf(

        "Window Duration: %d ms\n",

        SAMPLES * SAMPLE_MS
    );

    Serial.printf(

        "Stride: %d samples\n",

        STRIDE
    );

    Serial.printf(

        "AI Update: %d ms\n",

        STRIDE * SAMPLE_MS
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
    // Create queues and mutex
    // ---------------------------------

    sensorQueue = xQueueCreate(

        64,

        sizeof(SensorData)
    );

    resultQueue = xQueueCreate(

        1,

        sizeof(AIResult)
    );

    serialMutex =
        xSemaphoreCreateMutex();

    if (

        sensorQueue == nullptr ||

        resultQueue == nullptr ||

        serialMutex == nullptr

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

    // ---------------------------------
    // Create LED task
    // ---------------------------------

    BaseType_t ledOK = xTaskCreate(

        ledTask,

        "LED",

        2048,

        nullptr,

        1,

        &ledHandle
    );

    // ---------------------------------
    // Create AI task
    // ---------------------------------

    BaseType_t aiOK = xTaskCreate(

        aiTask,

        "EdgeAI",

        8192,

        nullptr,

        2,

        &aiHandle
    );

    // ---------------------------------
    // Create Sensor task
    // ---------------------------------

    BaseType_t sensorOK = xTaskCreate(

        sensorTask,

        "Sensor",

        4096,

        nullptr,

        3,

        &sensorHandle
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
    // Create Button task
    // ---------------------------------

    BaseType_t buttonOK = xTaskCreate(

        buttonTask,

        "Button",

        3072,

        nullptr,

        2,

        &buttonHandle
    );

    if (buttonOK == pdPASS) {

        serialPrintSafe(

            "Button Task OK (GPIO32)\n"
        );

    } else {

        serialPrintSafe(

            "Button Task FAILED\n"
        );
    }

    // ---------------------------------
    // Create Monitor task
    // ---------------------------------

    BaseType_t monitorOK = xTaskCreate(

        monitorTask,

        "Monitor",

        6144,

        nullptr,

        1,

        &monitorHandle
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

        "SYSTEM,READY,V0.11.2\n"
    );

    serialPrintSafe(

        "================================\n"
    );
}

// =====================================
// Arduino loop
// =====================================

void loop() {

    vTaskDelay(

        pdMS_TO_TICKS(1000)
    );
}