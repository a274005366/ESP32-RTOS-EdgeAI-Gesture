
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>

Adafruit_MPU6050 mpu;

const int leds[] = {25, 26, 27};

struct SensorData {
    uint32_t timestamp;
    float ax, ay, az;
    float gx, gy, gz;
};

QueueHandle_t sensorQueue;

// Task 1：六軸感測器取樣
void sensorTask(void *pvParameters) {
    sensors_event_t a, g, temp;
    SensorData data;

    TickType_t lastWakeTime = xTaskGetTickCount();

    while (1) {
        mpu.getEvent(&a, &g, &temp);

        data.timestamp = millis();
        data.ax = a.acceleration.x;
        data.ay = a.acceleration.y;
        data.az = a.acceleration.z;
        data.gx = g.gyro.x;
        data.gy = g.gyro.y;
        data.gz = g.gyro.z;

        xQueueSend(sensorQueue, &data, 0);

        // 每 20ms 取樣一次，50Hz
        vTaskDelayUntil(
            &lastWakeTime,
            pdMS_TO_TICKS(20)
        );
    }
}

// Task 2：資料收集與輸出
void dataTask(void *pvParameters) {
    SensorData data;

    int label = -1;

    while (1) {

        while (Serial.available()) {
            char cmd = Serial.read();

            if (cmd >= '0' && cmd <= '4') {
                label = cmd - '0';

                Serial.printf(
                    "# LABEL=%d\n", label
                );
            }

            if (cmd == 's' || cmd == 'S') {
                label = -1;
                Serial.println("# STOP");
            }
        }

        if (xQueueReceive(
            sensorQueue,
            &data,
            pdMS_TO_TICKS(20)
        ) == pdTRUE) {

            if (label >= 0) {
                Serial.printf(
                    "%lu,%.4f,%.4f,%.4f,"
                    "%.4f,%.4f,%.4f,%d\n",
                    (unsigned long)data.timestamp,
                    data.ax,
                    data.ay,
                    data.az,
                    data.gx,
                    data.gy,
                    data.gz,
                    label
                );
            }
        }
    }
}

// Task 3：LED 運作指示
void ledTask(void *pvParameters) {
    while (1) {
        for (int pin : leds) {
            digitalWrite(pin, HIGH);
            vTaskDelay(pdMS_TO_TICKS(150));

            digitalWrite(pin, LOW);
            vTaskDelay(pdMS_TO_TICKS(150));
        }
    }
}

void setup() {
    Serial.begin(115200);
    delay(1000);

    // 初始化 LED
    for (int pin : leds) {
        pinMode(pin, OUTPUT);
        digitalWrite(pin, LOW);
    }

    // 初始化 I2C
    Wire.begin(21, 22);
    Wire.setClock(100000);

    // 初始化 MPU6050
    if (!mpu.begin(0x68, &Wire) &&
        !mpu.begin(0x69, &Wire)) {

        Serial.println("MPU6050 FAIL");

        while (1) {
            delay(1000);
        }
    }

    // 設定感測器量測範圍
    mpu.setAccelerometerRange(
        MPU6050_RANGE_8_G
    );

    mpu.setGyroRange(
        MPU6050_RANGE_1000_DEG
    );

    mpu.setFilterBandwidth(
        MPU6050_BAND_21_HZ
    );

    // 建立 FreeRTOS Queue
    sensorQueue = xQueueCreate(
        64, sizeof(SensorData)
    );

    if (sensorQueue == NULL) {
        Serial.println("Queue FAIL");

        while (1) {
            delay(1000);
        }
    }

    // 顯示操作說明
    Serial.println("========================");
    Serial.println("V0.2 AI Data Collector");
    Serial.println("========================");
    Serial.println("MPU6050 OK");
    Serial.println("FreeRTOS Queue OK");
    Serial.println("0: Idle");
    Serial.println("1: Vertical");
    Serial.println("2: Horizontal");
    Serial.println("3: Circle");
    Serial.println("4: Unknown");
    Serial.println("S: Stop");
    Serial.println(
        "timestamp,ax,ay,az,gx,gy,gz,label"
    );

    // 建立 Sensor Task
    if (xTaskCreate(
        sensorTask, "Sensor",
        4096, NULL, 3, NULL
    ) != pdPASS) {
        Serial.println("Sensor Task FAIL");
    }

    // 建立 Data Task
    if (xTaskCreate(
        dataTask, "Data",
        4096, NULL, 2, NULL
    ) != pdPASS) {
        Serial.println("Data Task FAIL");
    }

    // 建立 LED Task
    if (xTaskCreate(
        ledTask, "LED",
        2048, NULL, 1, NULL
    ) != pdPASS) {
        Serial.println("LED Task FAIL");
    }
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}
