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
#include "gesture_model.h"

// =====================================
// V0.9.2A Motion Beat
// Gesture FSM Parameter Optimization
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

#define SAMPLE_MS 20
#define SAMPLES 100
#define STRIDE 5
#define AXES 6

#define CONFIDENCE_THRESHOLD 0.50f
#define STABLE_COUNT 2

#define REPORT_MS 10000
#define RESULT_TIMEOUT_MS 3000

// Button configuration

#define BUTTON_SAMPLE_MS 10
#define BUTTON_DEBOUNCE_MS 30

// Motion detection configuration

#define GRAVITY 9.81f

#define MOTION_ACC_START 1.5f
#define MOTION_GYRO_START 0.8f

#define MOTION_ACC_STOP 0.9f
#define MOTION_GYRO_STOP 0.35f

#define MOTION_START_COUNT 3
#define MOTION_STOP_COUNT 15

// Game FSM configuration
// Optimized in V0.9.2A

#define GAME_CONFIDENCE 0.60f
#define GAME_WARMUP_MS 200
#define GAME_STABLE_COUNT 2

static_assert(
    AI_FEATURES == 81,
    "Model must use 81 features"
);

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

enum GameState {
    IDLE,
    DETECTING,
    COLLECTING,
    CONFIRMING,
    TRIGGER,
    REARM
};

struct MotionState {

    bool active = false;
    bool triggered = false;

    uint32_t id = 0;

    uint32_t startTime = 0;
    uint32_t startCandidateTime = 0;
    uint32_t stopCandidateTime = 0;

    int startCount = 0;
    int stopCount = 0;

    int gameCandidate = -1;
    int gameCandidateCount = 0;

    float confidenceSum = 0;

    GameState state = IDLE;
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

    uint32_t motionStarts = 0;
    uint32_t motionEnds = 0;
    uint32_t motionCancels = 0;

    uint32_t buttonPresses = 0;

    uint32_t gameTriggers = 0;
    uint32_t gameRejected = 0;

    uint32_t gameGestureCount[5] = {0};

    uint64_t latencyTotal = 0;
    uint32_t latencyMin = UINT32_MAX;
    uint32_t latencyMax = 0;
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
// Thread-safe Serial output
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
// Original 81 features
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

        {0, 1}, {0, 2}, {1, 2},
        {3, 4}, {3, 5}, {4, 5},
        {0, 3}, {1, 4}, {2, 5}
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

            features[index++] = correlation;
        }
    }
}

// =====================================
// FSM helpers
// =====================================

const char *stateName(GameState state) {

    switch (state) {

        case IDLE:
            return "IDLE";

        case DETECTING:
            return "DETECTING";

        case COLLECTING:
            return "COLLECTING";

        case CONFIRMING:
            return "CONFIRMING";

        case TRIGGER:
            return "TRIGGER";

        case REARM:
            return "REARM";

        default:
            return "UNKNOWN";
    }
}

void changeState(
    MotionState &motion,
    GameState nextState
) {

    if (motion.state == nextState)
        return;

    motion.state = nextState;

    char message[128];

    snprintf(
        message,
        sizeof(message),

        "FSM,%lu,%s,%lu\n",

        (unsigned long)motion.id,

        stateName(nextState),

        (unsigned long)millis()
    );

    serialPrintSafe(message);
}

void resetGameCandidate(
    MotionState &motion
) {

    motion.gameCandidate = -1;
    motion.gameCandidateCount = 0;
    motion.confidenceSum = 0;
}

void resetMotion(
    MotionState &motion
) {

    motion.active = false;
    motion.triggered = false;

    motion.startCount = 0;
    motion.stopCount = 0;

    resetGameCandidate(motion);
}

// =====================================
// Motion detection
// =====================================

void updateMotion(
    MotionState &motion,
    const SensorData &sample
) {

    float ax = sample.value[0];
    float ay = sample.value[1];
    float az = sample.value[2];

    float gx = sample.value[3];
    float gy = sample.value[4];
    float gz = sample.value[5];

    float accMagnitude = sqrtf(
        ax * ax +
        ay * ay +
        az * az
    );

    float gyroMagnitude = sqrtf(
        gx * gx +
        gy * gy +
        gz * gz
    );

    float accDeviation =
        fabsf(accMagnitude - GRAVITY);

    bool moving = (

        accDeviation >= MOTION_ACC_START ||

        gyroMagnitude >= MOTION_GYRO_START
    );

    bool resting = (

        accDeviation <= MOTION_ACC_STOP &&

        gyroMagnitude <= MOTION_GYRO_STOP
    );

    char message[200];

    // ---------------------------------
    // IDLE / DETECTING
    // ---------------------------------

    if (!motion.active) {

        if (moving) {

            if (motion.startCount == 0) {

                motion.startCandidateTime =
                    sample.timestamp;

                changeState(
                    motion,
                    DETECTING
                );
            }

            motion.startCount++;

            if (
                motion.startCount >=
                MOTION_START_COUNT
            ) {

                motion.active = true;
                motion.triggered = false;

                motion.id++;

                motion.startTime =
                    motion.startCandidateTime;

                motion.startCount = 0;
                motion.stopCount = 0;

                resetGameCandidate(motion);

                portENTER_CRITICAL(
                    &statsMux
                );

                stats.motionStarts++;

                portEXIT_CRITICAL(
                    &statsMux
                );

                snprintf(
                    message,
                    sizeof(message),

                    "MOTION,START,%lu,%lu\n",

                    (unsigned long)motion.id,

                    (unsigned long)
                        motion.startTime
                );

                serialPrintSafe(message);

                changeState(
                    motion,
                    COLLECTING
                );
            }

        } else {

            motion.startCount = 0;

            changeState(
                motion,
                IDLE
            );
        }

        return;
    }

    // ---------------------------------
    // Motion end detection
    // V0.9.2A: 15 resting samples
    // ---------------------------------

    if (resting) {

        if (motion.stopCount == 0) {

            motion.stopCandidateTime =
                sample.timestamp;
        }

        motion.stopCount++;

        if (
            motion.stopCount >=
            MOTION_STOP_COUNT
        ) {

            snprintf(
                message,
                sizeof(message),

                "MOTION,END,%lu,%lu,%lu\n",

                (unsigned long)motion.id,

                (unsigned long)
                    motion.stopCandidateTime,

                (unsigned long)
                    sample.timestamp
            );

            serialPrintSafe(message);

            portENTER_CRITICAL(
                &statsMux
            );

            stats.motionEnds++;

            if (!motion.triggered) {

                stats.gameRejected++;
            }

            portEXIT_CRITICAL(
                &statsMux
            );

            if (!motion.triggered) {

                snprintf(
                    message,
                    sizeof(message),

                    "GAME,REJECT,%lu,"
                    "NO_CONFIRMED_GESTURE\n",

                    (unsigned long)motion.id
                );

                serialPrintSafe(message);
            }

            resetMotion(motion);

            changeState(
                motion,
                IDLE
            );
        }

    } else {

        motion.stopCount = 0;
    }
}

// =====================================
// Cancel motion on sampling error
// =====================================

void cancelMotion(
    MotionState &motion,
    uint32_t timestamp
) {

    if (motion.active) {

        char message[160];

        snprintf(
            message,
            sizeof(message),

            "MOTION,CANCEL,%lu,%lu,"
            "TIMING_ERROR\n",

            (unsigned long)motion.id,

            (unsigned long)timestamp
        );

        serialPrintSafe(message);

        portENTER_CRITICAL(&statsMux);

        stats.motionCancels++;

        portEXIT_CRITICAL(&statsMux);
    }

    resetMotion(motion);

    changeState(
        motion,
        IDLE
    );
}

// =====================================
// Game gesture FSM
// =====================================

void updateGameFSM(
    MotionState &motion,
    int prediction,
    float confidence,
    uint32_t sampleTime,
    uint32_t predictionTime
) {

    // No motion, no game event

    if (!motion.active)
        return;

    // One event per detected motion

    if (motion.triggered)
        return;

    // Avoid confirming while stopping

    if (motion.stopCount > 0) {

        resetGameCandidate(motion);

        return;
    }

    // Ignore early predictions

    uint32_t motionAge =
        sampleTime - motion.startTime;

    if (motionAge < GAME_WARMUP_MS) {

        resetGameCandidate(motion);

        changeState(
            motion,
            COLLECTING
        );

        return;
    }

    changeState(
        motion,
        CONFIRMING
    );

    // Valid game gestures:
    // 1 = Vertical
    // 2 = Horizontal
    // 3 = Circle

    bool validGesture = (

        prediction >= 1 &&

        prediction <= 3
    );

    // V0.9.2A confidence: 60%

    if (
        !validGesture ||

        confidence < GAME_CONFIDENCE
    ) {

        resetGameCandidate(motion);

        return;
    }

    // Require consecutive predictions

    if (
        prediction ==
        motion.gameCandidate
    ) {

        motion.gameCandidateCount++;

        motion.confidenceSum +=
            confidence;

    } else {

        motion.gameCandidate =
            prediction;

        motion.gameCandidateCount = 1;

        motion.confidenceSum =
            confidence;
    }

    // V0.9.2A stable count: 2

    if (
        motion.gameCandidateCount <
        GAME_STABLE_COUNT
    ) {

        return;
    }

    // ---------------------------------
    // Confirm gesture
    // ---------------------------------

    motion.triggered = true;

    uint32_t latency =
        predictionTime -
        motion.startTime;

    float avgConfidence =
        motion.confidenceSum /
        motion.gameCandidateCount;

    changeState(
        motion,
        TRIGGER
    );

    portENTER_CRITICAL(&statsMux);

    stats.gameTriggers++;

    stats.gameGestureCount[
        prediction
    ]++;

    stats.latencyTotal += latency;

    if (latency < stats.latencyMin) {

        stats.latencyMin = latency;
    }

    if (latency > stats.latencyMax) {

        stats.latencyMax = latency;
    }

    portEXIT_CRITICAL(&statsMux);

    // ---------------------------------
    // Send unique game gesture event
    //
    // GESTURE,id,label,confidence,
    // onset_ms,confirm_ms,latency_ms
    // ---------------------------------

    char message[256];

    snprintf(
        message,
        sizeof(message),

        "GESTURE,%lu,%s,%.3f,"
        "%lu,%lu,%lu\n",

        (unsigned long)motion.id,

        AI_LABELS[prediction],

        avgConfidence,

        (unsigned long)
            motion.startTime,

        (unsigned long)
            predictionTime,

        (unsigned long)
            latency
    );

    serialPrintSafe(message);

    // Lock until motion ends

    changeState(
        motion,
        REARM
    );
}

// =====================================
// Task 1: Sensor Task
// Priority 3
// Sampling rate: 50 Hz
// =====================================

void sensorTask(void *parameter) {

    TickType_t lastWake =
        xTaskGetTickCount();

    sensors_event_t acc;
    sensors_event_t gyro;
    sensors_event_t temp;

    SensorData sample;

    while (true) {

        bool valid =
            mpu.getEvent(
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

            for (int i = 0; i < AXES; i++) {

                if (
                    !isfinite(sample.value[i])
                ) {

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

            pdMS_TO_TICKS(
                SAMPLE_MS
            )
        );
    }
}

// =====================================
// Task 2: Edge AI Task
// Priority 2
// AI update: 100 ms
// =====================================

void aiTask(void *parameter) {

    static float window[SAMPLES][AXES];

    static float features[AI_FEATURES];

    SensorData sample;
    AIResult result;

    MotionState motion;

    int count = 0;

    uint32_t previousTime = 0;

    bool hasPrevious = false;

    int stableGesture = 0;
    int candidateGesture = -1;
    int candidateCount = 0;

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

        // ---------------------------------
        // Check sampling interval
        // ---------------------------------

        if (hasPrevious) {

            uint32_t dt =
                sample.timestamp -
                previousTime;

            if (dt < 15 || dt > 25) {

                count = 0;

                candidateCount = 0;
                candidateGesture = -1;

                stableGesture = 0;

                cancelMotion(
                    motion,
                    sample.timestamp
                );

                portENTER_CRITICAL(
                    &statsMux
                );

                stats.timingErrors++;

                portEXIT_CRITICAL(
                    &statsMux
                );
            }
        }

        previousTime =
            sample.timestamp;

        hasPrevious = true;

        // ---------------------------------
        // Motion detection at 50 Hz
        // ---------------------------------

        updateMotion(
            motion,
            sample
        );

        // ---------------------------------
        // Fill sliding window
        // ---------------------------------

        for (int a = 0; a < AXES; a++) {

            window[count][a] =
                sample.value[a];
        }

        count++;

        if (count < SAMPLES) {

            continue;
        }

        // ---------------------------------
        // Feature extraction
        // ---------------------------------

        int64_t t0 =
            esp_timer_get_time();

        extractFeatures(
            window,
            features
        );

        int64_t t1 =
            esp_timer_get_time();

        // ---------------------------------
        // Random Forest inference
        // ---------------------------------

        float confidence = 0;

        int prediction =
            predictGesture(
                features,
                &confidence
            );

        int64_t t2 =
            esp_timer_get_time();

        uint32_t predictionTime =
            millis();

        // Defensive validation

        if (
            prediction < 0 ||

            prediction > 4 ||

            !isfinite(confidence)
        ) {

            prediction = 4;

            confidence = 0;
        }

        // ---------------------------------
        // Original LED confidence filtering
        // ---------------------------------

        bool lowConfidence =

            confidence <
            CONFIDENCE_THRESHOLD;

        int filteredGesture =

            lowConfidence ?

            4 : prediction;

        // ---------------------------------
        // Original LED stabilization
        // ---------------------------------

        if (
            filteredGesture ==
            candidateGesture
        ) {

            if (
                candidateCount <
                STABLE_COUNT
            ) {

                candidateCount++;
            }

        } else {

            candidateGesture =
                filteredGesture;

            candidateCount = 1;
        }

        if (
            candidateCount >=
            STABLE_COUNT
        ) {

            stableGesture =
                candidateGesture;
        }

        // ---------------------------------
        // Prepare AI result
        // ---------------------------------

        result.rawGesture =
            prediction;

        result.gesture =
            stableGesture;

        result.confidence =
            confidence;

        result.featureTime =
            (uint32_t)(t1 - t0);

        result.inferenceTime =
            (uint32_t)(t2 - t1);

        // ---------------------------------
        // Update performance statistics
        // ---------------------------------

        portENTER_CRITICAL(&statsMux);

        stats.aiCount++;

        if (lowConfidence) {

            stats.lowConfidence++;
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
            stableGesture
        ]++;

        portEXIT_CRITICAL(&statsMux);

        // ---------------------------------
        // Send result to LED Task
        // ---------------------------------

        xQueueOverwrite(
            resultQueue,
            &result
        );

        // ---------------------------------
        // Game FSM
        // Separate from LED classification
        // ---------------------------------

        updateGameFSM(

            motion,

            prediction,

            confidence,

            sample.timestamp,

            predictionTime
        );

        // ---------------------------------
        // Original V0.7 Serial format
        // Compatible with evaluate_device.py
        // ---------------------------------

        snprintf(
            message,
            sizeof(message),

            "Raw: %s | Output: %s"
            " | Conf: %.1f%%"
            " | Feature: %lu us"
            " | AI: %lu us\n",

            AI_LABELS[prediction],

            AI_LABELS[stableGesture],

            confidence * 100.0f,

            (unsigned long)
                result.featureTime,

            (unsigned long)
                result.inferenceTime
        );

        serialPrintSafe(message);

        // ---------------------------------
        // Motion prediction telemetry
        // ---------------------------------

        if (motion.active) {

            uint32_t elapsed =
                predictionTime -
                motion.startTime;

            snprintf(
                message,
                sizeof(message),

                "PRED,%lu,%lu,%lu,"
                "%s,%s,%.3f,%lu\n",

                (unsigned long)
                    motion.id,

                (unsigned long)
                    sample.timestamp,

                (unsigned long)
                    predictionTime,

                AI_LABELS[prediction],

                AI_LABELS[stableGesture],

                confidence,

                (unsigned long)
                    elapsed
            );

            serialPrintSafe(message);
        }

        // ---------------------------------
        // Sliding window: 95% overlap
        // ---------------------------------

        memmove(

            window,

            window + STRIDE,

            (SAMPLES - STRIDE) *
            sizeof(window[0])
        );

        count =
            SAMPLES - STRIDE;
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

        if (
            xQueueReceive(
                resultQueue,
                &result,
                pdMS_TO_TICKS(20)
            ) == pdTRUE
        ) {

            if (
                gesture != result.gesture
            ) {

                blink = true;

                lastBlink = millis();
            }

            gesture =
                result.gesture;

            lastResult =
                millis();

            receivedResult = true;
        }

        // Turn off LEDs if AI stops

        if (
            receivedResult &&

            millis() - lastResult >
            RESULT_TIMEOUT_MS
        ) {

            gesture = 0;
        }

        switch (gesture) {

            case 0:

                // Idle

                setLEDs(
                    false,
                    false,
                    false
                );

                break;

            case 1:

                // Vertical

                setLEDs(
                    true,
                    false,
                    false
                );

                break;

            case 2:

                // Horizontal

                setLEDs(
                    false,
                    true,
                    false
                );

                break;

            case 3:

                // Circle

                setLEDs(
                    false,
                    false,
                    true
                );

                break;

            case 4:
            default:

                // Unknown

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
// Report interval: 10 seconds
// =====================================

void monitorTask(void *parameter) {

    TickType_t lastWake =
        xTaskGetTickCount();

    uint32_t previousTime =
        millis();

    uint32_t previousSamples = 0;
    uint32_t previousAI = 0;

    while (true) {

        vTaskDelayUntil(
            &lastWake,

            pdMS_TO_TICKS(
                REPORT_MS
            )
        );

        PerformanceStats snapshot;

        portENTER_CRITICAL(&statsMux);

        snapshot = stats;

        portEXIT_CRITICAL(&statsMux);

        uint32_t now = millis();

        float elapsed =
            (now - previousTime) /
            1000.0f;

        float sampleRate = 0;
        float aiRate = 0;

        if (elapsed > 0) {

            sampleRate =

                (snapshot.sensorSamples -
                 previousSamples) /

                elapsed;

            aiRate =

                (snapshot.aiCount -
                 previousAI) /

                elapsed;
        }

        previousTime = now;

        previousSamples =
            snapshot.sensorSamples;

        previousAI =
            snapshot.aiCount;

        double avgFeature = 0;
        double avgInference = 0;
        double avgLatency = 0;

        float lowConfRate = 0;
        float dropRate = 0;

        if (snapshot.sensorSamples > 0) {

            dropRate =

                100.0f *

                snapshot.droppedSamples /

                snapshot.sensorSamples;
        }

        if (snapshot.aiCount > 0) {

            avgFeature =

                (double)
                    snapshot.featureTotal /

                snapshot.aiCount;

            avgInference =

                (double)
                    snapshot.inferenceTotal /

                snapshot.aiCount;

            lowConfRate =

                100.0f *

                snapshot.lowConfidence /

                snapshot.aiCount;
        }

        if (snapshot.gameTriggers > 0) {

            avgLatency =

                (double)
                    snapshot.latencyTotal /

                snapshot.gameTriggers;
        }

        uint32_t featureMin =

            snapshot.aiCount ?

            snapshot.featureMin : 0;

        uint32_t inferenceMin =

            snapshot.aiCount ?

            snapshot.inferenceMin : 0;

        uint32_t latencyMin =

            snapshot.gameTriggers ?

            snapshot.latencyMin : 0;

        unsigned long buttonHWM =

            buttonHandle ?

            (unsigned long)
                uxTaskGetStackHighWaterMark(
                    buttonHandle
                )

            : 0;

        char report[2400];

        snprintf(
            report,
            sizeof(report),

            "\n"
            "========================================\n"
            " V0.9.2A MOTION BEAT PERFORMANCE\n"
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
            "Button HWM      : %lu\n"

            "\n[Gesture Distribution]\n"

            "Idle            : %lu\n"
            "Vertical        : %lu\n"
            "Horizontal      : %lu\n"
            "Circle          : %lu\n"
            "Unknown         : %lu\n"

            "\n[Motion Beat Events]\n"

            "Motion starts   : %lu\n"
            "Motion ends     : %lu\n"
            "Motion cancels  : %lu\n"
            "Button presses  : %lu\n"

            "\n[Game FSM Performance]\n"

            "Game triggers   : %lu\n"
            "Game rejected   : %lu\n"
            "Vertical events : %lu\n"
            "Horizontal events: %lu\n"
            "Circle events   : %lu\n"
            "Latency avg     : %.2f ms\n"
            "Latency min     : %lu ms\n"
            "Latency max     : %lu ms\n"

            "========================================\n\n",

            (unsigned long)
                (now / 1000),

            sampleRate,

            (unsigned long)
                snapshot.sensorAttempts,

            (unsigned long)
                snapshot.sensorSamples,

            (unsigned long)
                snapshot.invalidSamples,

            (unsigned long)
                snapshot.droppedSamples,

            dropRate,

            (unsigned long)
                snapshot.timingErrors,

            aiRate,

            (unsigned long)
                snapshot.aiCount,

            lowConfRate,

            avgFeature,

            (unsigned long)
                featureMin,

            (unsigned long)
                snapshot.featureMax,

            avgInference,

            (unsigned long)
                inferenceMin,

            (unsigned long)
                snapshot.inferenceMax,

            (avgFeature + avgInference) /
                1000.0,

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

            buttonHWM,

            (unsigned long)
                snapshot.gestureCount[0],

            (unsigned long)
                snapshot.gestureCount[1],

            (unsigned long)
                snapshot.gestureCount[2],

            (unsigned long)
                snapshot.gestureCount[3],

            (unsigned long)
                snapshot.gestureCount[4],

            (unsigned long)
                snapshot.motionStarts,

            (unsigned long)
                snapshot.motionEnds,

            (unsigned long)
                snapshot.motionCancels,

            (unsigned long)
                snapshot.buttonPresses,

            (unsigned long)
                snapshot.gameTriggers,

            (unsigned long)
                snapshot.gameRejected,

            (unsigned long)
                snapshot.gameGestureCount[1],

            (unsigned long)
                snapshot.gameGestureCount[2],

            (unsigned long)
                snapshot.gameGestureCount[3],

            avgLatency,

            (unsigned long)
                latencyMin,

            (unsigned long)
                snapshot.latencyMax
        );

        serialPrintSafe(report);
    }
}

// =====================================
// Task 5: Physical Button Task
// Priority 2
// Non-blocking debounce
// =====================================

void buttonTask(void *parameter) {

    TickType_t lastWake =
        xTaskGetTickCount();

    int lastRawState =
        digitalRead(BUTTON_PIN);

    int stableState =
        lastRawState;

    uint32_t lastChangeTime =
        millis();

    uint32_t buttonEventId = 0;

    char message[160];

    while (true) {

        uint32_t now =
            millis();

        int rawState =
            digitalRead(BUTTON_PIN);

        // Detect electrical state change

        if (
            rawState != lastRawState
        ) {

            lastRawState =
                rawState;

            lastChangeTime =
                now;
        }

        // Debounce

        if (

            rawState != stableState &&

            now - lastChangeTime >=
                BUTTON_DEBOUNCE_MS
        ) {

            stableState =
                rawState;

            // Trigger only on press

            if (stableState == LOW) {

                buttonEventId++;

                portENTER_CRITICAL(
                    &statsMux
                );

                stats.buttonPresses++;

                portEXIT_CRITICAL(
                    &statsMux
                );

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
        "V0.9.2A Motion Beat"
    );

    Serial.println(
        "FreeRTOS + Edge AI"
    );

    Serial.println(
        "Gesture FSM Optimization"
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

    Serial.println(
        "Sample Rate: 50 Hz"
    );

    Serial.println(
        "Window: 100 samples"
    );

    Serial.println(
        "Stride: 5 samples"
    );

    Serial.println(
        "AI Update: 100 ms"
    );

    Serial.println(
        "Window Overlap: 95%"
    );

    Serial.println(
        "LED Confidence: 50%"
    );

    Serial.println(
        "LED Stable Count: 2"
    );

    Serial.printf(
        "Game Confidence: %.0f%%\n",
        GAME_CONFIDENCE * 100.0f
    );

    Serial.printf(
        "Game Warmup: %d ms\n",
        GAME_WARMUP_MS
    );

    Serial.printf(
        "Game Stable Count: %d\n",
        GAME_STABLE_COUNT
    );

    Serial.printf(
        "Motion Start Count: %d\n",
        MOTION_START_COUNT
    );

    Serial.printf(
        "Motion Stop Count: %d\n",
        MOTION_STOP_COUNT
    );

    Serial.println(
        "Single Trigger: ENABLED"
    );

    Serial.println(
        "Motion Detection: ENABLED"
    );

    Serial.println(
        "Physical Button: GPIO32"
    );

    Serial.println(
        "Button Debounce: 30 ms"
    );

    // ---------------------------------
    // Create FreeRTOS queues and mutex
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
    // Create LED Task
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
    // Create Edge AI Task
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
    // Create Sensor Task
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

            vTaskDelete(
                sensorHandle
            );
        }

        if (aiHandle) {

            vTaskDelete(
                aiHandle
            );
        }

        if (ledHandle) {

            vTaskDelete(
                ledHandle
            );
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
    // Create Monitor Task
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
        "Gesture FSM Ready!\n"
    );

    serialPrintSafe(
        "SYSTEM,READY,V0.9.2A\n"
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