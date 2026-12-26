#pragma once

#include <Arduino.h>
#include <esp_arduino_version.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/semphr.h>

void serialPrintSafe(const char *message);
void printTaskCore(const char *name);

namespace IdleCountdown {

constexpr uint32_t AI_TIMEOUT_MS = 300;

hw_timer_t *timer = nullptr;
SemaphoreHandle_t timerSemaphore = nullptr;
TaskHandle_t taskHandle = nullptr;

portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;

volatile uint32_t timerTicks = 0;
volatile bool timerActive = false;

struct AIState {
    int gesture = 4;
    uint32_t timestamp = 0;
    uint32_t sequence = 0;
    uint32_t invalidSequence = 0;
};

AIState ai;

bool armed = false;
bool counting = false;

uint32_t sessionId = 0;
uint32_t armSequence = 0;
uint32_t startInvalidSequence = 0;

int lastNumber = -1;

// Hardware Timer ISR

void IRAM_ATTR timerISR() {

    BaseType_t higherPriorityTaskWoken = pdFALSE;

    portENTER_CRITICAL_ISR(&mux);

    bool active = timerActive;

    if (active) {
        timerTicks++;
    }

    portEXIT_CRITICAL_ISR(&mux);

    if (active) {

        xSemaphoreGiveFromISR(
            timerSemaphore,
            &higherPriorityTaskWoken
        );

        if (higherPriorityTaskWoken == pdTRUE) {
            portYIELD_FROM_ISR();
        }
    }
}

// Receive Edge AI prediction

void updateAI(int gesture) {

    uint32_t now = millis();

    portENTER_CRITICAL(&mux);

    if (
        gesture != 0 ||
        (
            ai.sequence != 0 &&
            now - ai.timestamp > AI_TIMEOUT_MS
        )
    ) {
        ai.invalidSequence++;
    }

    ai.gesture = gesture;
    ai.timestamp = now;
    ai.sequence++;

    portEXIT_CRITICAL(&mux);
}

AIState readAI() {

    AIState snapshot;

    portENTER_CRITICAL(&mux);
    snapshot = ai;
    portEXIT_CRITICAL(&mux);

    return snapshot;
}

uint32_t readTicks() {

    uint32_t ticks;

    portENTER_CRITICAL(&mux);
    ticks = timerTicks;
    portEXIT_CRITICAL(&mux);

    return ticks;
}

// Timer control

void stopTimer() {

    portENTER_CRITICAL(&mux);
    timerActive = false;
    portEXIT_CRITICAL(&mux);

    timerStop(timer);
    timerWrite(timer, 0);

    portENTER_CRITICAL(&mux);
    timerTicks = 0;
    portEXIT_CRITICAL(&mux);

    while (
        xSemaphoreTake(timerSemaphore, 0)
        == pdTRUE
    ) {
    }

    counting = false;
    lastNumber = -1;
}

void startTimer() {

    stopTimer();

    portENTER_CRITICAL(&mux);
    timerTicks = 0;
    timerActive = true;
    portEXIT_CRITICAL(&mux);

#if ESP_ARDUINO_VERSION_MAJOR < 3
    timerAlarmEnable(timer);
#endif

    timerStart(timer);

    counting = true;
}

// UART telemetry

void sendState(const char *state) {

    char message[100];

    snprintf(
        message,
        sizeof(message),
        "COUNTDOWN,%lu,%s\n",
        (unsigned long)sessionId,
        state
    );

    serialPrintSafe(message);
}

void sendNumber(int number) {

    char text[8];

    snprintf(text, sizeof(text), "%d", number);

    sendState(text);
}

void arm(uint32_t id) {

    stopTimer();

    sessionId = id;
    armSequence = readAI().sequence;

    armed = true;

    sendState("WAIT");
}

void cancel() {

    stopTimer();

    armed = false;

    sendState("CANCELLED");
}

// UART command parser

void processCommand(const char *command) {

    unsigned long id = 0;

    if (
        sscanf(
            command,
            "COUNTDOWN,ARM,%lu",
            &id
        ) == 1
    ) {

        arm((uint32_t)id);

        return;
    }

    if (
        sscanf(
            command,
            "COUNTDOWN,CANCEL,%lu",
            &id
        ) == 1
    ) {

        if ((uint32_t)id == sessionId) {
            cancel();
        }
    }
}

void readCommands() {

    static char buffer[100];
    static size_t length = 0;
    static bool overflow = false;

    for (
        int i = 0;
        i < 128 && Serial.available();
        i++
    ) {

        char c = (char)Serial.read();

        if (c == '\r') {
            continue;
        }

        if (c == '\n') {

            if (!overflow) {

                buffer[length] = '\0';

                processCommand(buffer);
            }

            length = 0;
            overflow = false;

            continue;
        }

        if (overflow) {
            continue;
        }

        if (length < sizeof(buffer) - 1) {

            buffer[length++] = c;

        } else {

            overflow = true;
        }
    }
}

// Countdown Task

void countdownTask(void *parameter) {

    printTaskCore("countdown");

    while (true) {

        xSemaphoreTake(
            timerSemaphore,
            pdMS_TO_TICKS(10)
        );

        readCommands();

        if (!armed) {
            continue;
        }

        AIState snapshot = readAI();

        bool fresh =

            snapshot.sequence != armSequence &&

            millis() - snapshot.timestamp
                <= AI_TIMEOUT_MS;

        bool idle =

            fresh && snapshot.gesture == 0;

        // Reset when any non-Idle occurs.

        if (counting) {

            bool interrupted =

                snapshot.invalidSequence !=
                startInvalidSequence;

            if (!idle || interrupted) {

                stopTimer();

                sendState("RESET");

                continue;
            }
        }

        // Start only after fresh Idle.

        if (!counting) {

            if (!idle) {
                continue;
            }

            startInvalidSequence =
                snapshot.invalidSequence;

            startTimer();

            lastNumber = 3;

            sendNumber(3);

            continue;
        }

        // Read hardware interrupt count.

        uint32_t ticks = readTicks();

        // Three hardware interrupts = 3 seconds.

        if (ticks >= 3) {

            snapshot = readAI();

            bool valid =

                snapshot.gesture == 0 &&

                snapshot.invalidSequence ==
                    startInvalidSequence &&

                millis() - snapshot.timestamp
                    <= AI_TIMEOUT_MS;

            stopTimer();

            if (!valid) {

                sendState("RESET");

                continue;
            }

            armed = false;

            sendState("START");

            continue;
        }

        int remaining = 3 - (int)ticks;

        if (remaining != lastNumber) {

            lastNumber = remaining;

            sendNumber(remaining);
        }
    }
}

// Hardware Timer initialization

bool begin(BaseType_t core) {

    timerSemaphore = xSemaphoreCreateBinary();

    if (timerSemaphore == nullptr) {
        return false;
    }

#if ESP_ARDUINO_VERSION_MAJOR >= 3

    timer = timerBegin(1000000);

    if (timer == nullptr) {
        return false;
    }

    timerStop(timer);

    timerAttachInterrupt(timer, &timerISR);

    timerAlarm(
        timer,
        1000000,
        true,
        0
    );

#else

    timer = timerBegin(0, 80, true);

    if (timer == nullptr) {
        return false;
    }

    timerStop(timer);

    timerAttachInterrupt(
        timer,
        &timerISR,
        true
    );

    timerAlarmWrite(
        timer,
        1000000,
        true
    );

    timerAlarmEnable(timer);

#endif

    timerWrite(timer, 0);

    BaseType_t ok =

        xTaskCreatePinnedToCore(
            countdownTask,
            "Countdown",
            4096,
            nullptr,
            2,
            &taskHandle,
            core
        );

    if (ok != pdPASS) {
        return false;
    }

    serialPrintSafe(
        "COUNTDOWN_SYSTEM,READY\n"
    );

    return true;
}

}