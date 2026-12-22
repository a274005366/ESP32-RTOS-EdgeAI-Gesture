#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

Adafruit_MPU6050 mpu;

const int leds[] = {25, 26, 27};

// LED 測試任務
void ledTask(void *pvParameters) {
    while (1) {
        for (int pin : leds) {
            digitalWrite(pin, HIGH);
            vTaskDelay(pdMS_TO_TICKS(500));

            digitalWrite(pin, LOW);
            vTaskDelay(pdMS_TO_TICKS(200));
        }
    }
}

// 六軸感測器任務
void sensorTask(void *pvParameters) {
    sensors_event_t a, g, temp;

    TickType_t lastWakeTime = xTaskGetTickCount();
    int count = 0;

    while (1) {
        mpu.getEvent(&a, &g, &temp);

        count++;

        if (count >= 10) {
            count = 0;

            Serial.printf(
                "AX=%.2f AY=%.2f AZ=%.2f "
                "GX=%.2f GY=%.2f GZ=%.2f\n",
                a.acceleration.x,
                a.acceleration.y,
                a.acceleration.z,
                g.gyro.x,
                g.gyro.y,
                g.gyro.z
            );
        }

        // 每 20ms 取樣一次，50Hz
        vTaskDelayUntil(
            &lastWakeTime,
            pdMS_TO_TICKS(20)
        );
    }
}

void setup() {
    Serial.begin(115200);
    delay(1000);

    Serial.println("====================");
    Serial.println("V0.1 Hardware Test");
    Serial.println("====================");

    // 初始化 LED
    for (int pin : leds) {
        pinMode(pin, OUTPUT);
        digitalWrite(pin, LOW);
    }

    // 初始化 I2C
    Wire.begin(21, 22);
    Wire.setClock(100000);

    // 掃描 I2C 裝置
    Serial.println("Scanning I2C...");

    for (int addr = 1; addr < 127; addr++) {
        Wire.beginTransmission(addr);

        if (Wire.endTransmission() == 0) {
            Serial.printf(
                "I2C found: 0x%02X\n", addr
            );
        }
    }

    // 建立 LED 任務
    if (xTaskCreate(
        ledTask,
        "LED",
        2048,
        NULL,
        1,
        NULL
    ) != pdPASS) {
        Serial.println("LED Task FAIL");
    }

    // 初始化 MPU6050
    if (!mpu.begin(0x68, &Wire) &&
        !mpu.begin(0x69, &Wire)) {

        Serial.println("MPU6050 FAIL");
        Serial.println("Please check wiring!");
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

    // 建立感測器任務
    if (xTaskCreate(
        sensorTask,
        "Sensor",
        4096,
        NULL,
        3,
        NULL
    ) != pdPASS) {
        Serial.println("Sensor Task FAIL");
    }
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}