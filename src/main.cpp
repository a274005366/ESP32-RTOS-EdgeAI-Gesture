
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <esp_timer.h>
#include <math.h>
#include "gesture_model.h"

// =====================================
// V0.6 FreeRTOS + Edge AI Fast Response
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
    int gesture;
    float confidence;
    uint32_t featureTime;
    uint32_t inferenceTime;
};

QueueHandle_t sensorQueue;
QueueHandle_t resultQueue;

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

    // 1. Original 36 features

    for (int a = 0; a < AXES; a++) {

        double sum = 0;
        double sumSq = 0;

        double minimum = data[0][a];
        double maximum = data[0][a];

        for (int i = 0; i < SAMPLES; i++) {

            double x = data[i][a];

            sum += x;
            sumSq += x * x;

            if (x < minimum) minimum = x;
            if (x > maximum) maximum = x;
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

    // 2. Additional 30 temporal features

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

    // 3. Additional 6 magnitude features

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

    // 4. Additional 9 correlations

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
// Task 1: MPU6050 Sensor
// Priority 3
// Sampling rate: 50 Hz
// =====================================

void sensorTask(void *parameter) {

    TickType_t lastWake = xTaskGetTickCount();

    sensors_event_t acc;
    sensors_event_t gyro;
    sensors_event_t temp;

    SensorData sample;

    while (true) {

        mpu.getEvent(&acc, &gyro, &temp);

        sample.timestamp = millis();

        sample.value[0] = acc.acceleration.x;
        sample.value[1] = acc.acceleration.y;
        sample.value[2] = acc.acceleration.z;

        sample.value[3] = gyro.gyro.x;
        sample.value[4] = gyro.gyro.y;
        sample.value[5] = gyro.gyro.z;

        bool valid = true;

        for (int i = 0; i < AXES; i++) {

            if (!isfinite(sample.value[i])) {
                valid = false;
            }
        }

        if (valid) {
            xQueueSend(sensorQueue, &sample, 0);
        }

        vTaskDelayUntil(
            &lastWake,
            pdMS_TO_TICKS(SAMPLE_MS)
        );
    }
}

// =====================================
// Task 2: Edge AI
// Priority 2
// AI update interval: 200 ms
// =====================================

void aiTask(void *parameter) {

    static float window[SAMPLES][AXES];
    static float features[AI_FEATURES];

    SensorData sample;
    AIResult result;

    int count = 0;

    uint32_t previousTime = 0;
    bool hasPrevious = false;

    while (true) {

        if (xQueueReceive(
            sensorQueue,
            &sample,
            portMAX_DELAY
        ) != pdTRUE) {
            continue;
        }

        // Reject discontinuous sample windows

        if (hasPrevious) {

            uint32_t dt =
                sample.timestamp - previousTime;

            if (dt < 15 || dt > 25) {
                count = 0;
            }
        }

        previousTime = sample.timestamp;
        hasPrevious = true;

        for (int a = 0; a < AXES; a++) {
            window[count][a] = sample.value[a];
        }

        count++;

        if (count < SAMPLES) {
            continue;
        }

        // Feature extraction timing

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

        result.gesture = prediction;
        result.confidence = confidence;
        result.featureTime = t1 - t0;
        result.inferenceTime = t2 - t1;

        // Send latest result to LED task

        xQueueOverwrite(
            resultQueue,
            &result
        );

        // Serial monitor output

        Serial.printf(
            "AI: %s | Confidence: %.1f%%"
            " | Feature: %lu us"
            " | Inference: %lu us\n",
            AI_LABELS[prediction],
            confidence * 100.0f,
            (unsigned long)result.featureTime,
            (unsigned long)result.inferenceTime
        );

        // Sliding window: 90% overlap
        // Keep 90 samples and collect 10 new samples

        for (int i = 0;
             i < SAMPLES - STRIDE;
             i++) {

            for (int a = 0; a < AXES; a++) {

                window[i][a] =
                    window[i + STRIDE][a];
            }
        }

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
// Task 3: LED Control
// Priority 1
// =====================================

void ledTask(void *parameter) {

    AIResult result;

    int gesture = 0;
    bool blink = false;

    uint32_t lastBlink = millis();

    while (true) {

        if (xQueueReceive(
            resultQueue,
            &result,
            pdMS_TO_TICKS(50)
        ) == pdTRUE) {

            gesture = result.gesture;
        }

        switch (gesture) {

            case 0:
                // Idle
                setLEDs(false, false, false);
                break;

            case 1:
                // Vertical
                setLEDs(true, false, false);
                break;

            case 2:
                // Horizontal
                setLEDs(false, true, false);
                break;

            case 3:
                // Circle
                setLEDs(false, false, true);
                break;

            case 4:
            default:
                // Unknown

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
    Serial.println("==============================");
    Serial.println("V0.6 FreeRTOS + Edge AI");
    Serial.println("Fast Response Mode");
    Serial.println("==============================");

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

    // Create FreeRTOS queues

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

    // Create FreeRTOS tasks

    BaseType_t ledOK = xTaskCreate(
        ledTask,
        "LED",
        2048,
        nullptr,
        1,
        nullptr
    );

    BaseType_t aiOK = xTaskCreate(
        aiTask,
        "EdgeAI",
        8192,
        nullptr,
        2,
        nullptr
    );

    BaseType_t sensorOK = xTaskCreate(
        sensorTask,
        "Sensor",
        4096,
        nullptr,
        3,
        nullptr
    );

    if (sensorOK != pdPASS ||
        aiOK != pdPASS ||
        ledOK != pdPASS) {

        Serial.println("Task creation FAILED");

        return;
    }

    Serial.println("All RTOS tasks started");
    Serial.println("Edge AI Ready!");
    Serial.println("==============================");
}

// =====================================
// Arduino loop
// =====================================

void loop() {

    vTaskDelay(pdMS_TO_TICKS(1000));
}
