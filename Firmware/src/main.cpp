#include <Arduino.h>
#include <Wire.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "calibration.h"
#include "config_pins.h"
#include "protocol.h"
#include "sensors.h"
#include "servo_driver.h"

namespace {

SemaphoreHandle_t gI2cMutex = nullptr;
CalibrationManager gCal;
SensorManager gSensors;
ServoDriver gServos;
SerialProtocol gProtocol;

uint32_t gTxSeq = 0;
uint32_t gBinRxLastSeq = 0;
bool gDiagStream = false;
uint32_t gLastDiagMs = 0;
bool gOverrunSticky = false;
int64_t gNextControlUs = 0;
float gPrevBinRad[NUM_SERVOS] = {0.0f};
bool gBinRadInit = false;
constexpr float MAX_BIN_RAD_STEP_20MS = 0.30f;  // 15 rad/s (>11.32 rad/s measured peak)

void printHelp() {
    Serial.println(F("\n--- AmazingHand ESP32-S3 Menu (500000 baud) ---"));
    Serial.println(F("  help / ?                 : show this menu"));
    Serial.println(F("  diag [on|off]            : scan I2C & print/toggle 5 Hz IMU + 8x ADC live"));
    Serial.println(F("  gyrocal                  : zero gyro bias + reset 6-DOF gravity (hold still!)"));
    Serial.println(F("  center | 90              : soft-move all 8 servos to 0.0 rad (90 deg)"));
    Serial.println(F("  home                     : soft-move all 8 servos to HOME_CTRL standing pose"));
    Serial.println(F("  autocal [ch]             : 5-pt sweep calibration (0..180 deg) -> save NVS"));
    Serial.println(F("  calshow                  : show NVS servo calibration table"));
    Serial.println(F("  calreset                 : reset NVS calibration to defaults"));
    Serial.println(F("  trim <ch> <offset_us>    : shift zero pulse (1500 + offset_us) & save NVS"));
    Serial.println(F("  limit <ch> <min> <max>   : set [min_us, max_us] limits & save NVS"));
    Serial.println(F("  move <ch> <rad>          : move single servo (clamped, local test)"));
    Serial.println(F("  off | stop | estop       : disable PCA9685 OE (safe cutoff)"));
    Serial.println(F("  bin                      : enter 50 Hz binary mode (deploy_rl.py)"));
}

void printDiagSnapshot(bool scanBus) {
    if (scanBus) {
        Serial.printf("I2C(GPIO %d/%d): PCA9685(0x%02X)=%s, GY521(0x%02X, ID=0x%02X)=%s\n",
                      PIN_I2C_SDA, PIN_I2C_SCL, PCA9685_I2C_ADDR,
                      gSensors.probeI2cDevice(PCA9685_I2C_ADDR) ? "OK" : "MISSING",
                      MPU6050_I2C_ADDR, gSensors.getWhoAmI(),
                      gSensors.isImuOk() ? "OK" : "MISSING");
    }
    ImuData imu = gSensors.getImuSnapshot();
    float bias[3];
    gSensors.getGyroBias(bias);
    float mv[NUM_SERVOS];
    float rad[NUM_SERVOS];
    gSensors.readAllServosRad(gCal, rad, mv);

    Serial.printf("IMU grav=[%+.3f,%+.3f,%+.3f] gyro=[%+.3f,%+.3f,%+.3f] (bias=[%+.3f,%+.3f,%+.3f]) accG=[%+.3f,%+.3f,%+.3f]\n",
                  imu.gravity[0], imu.gravity[1], imu.gravity[2],
                  imu.gyroRads[0], imu.gyroRads[1], imu.gyroRads[2],
                  bias[0], bias[1], bias[2],
                  imu.accG[0], imu.accG[1], imu.accG[2]);
    if (scanBus && (fabsf(imu.gyroRads[0]) > 0.08f || fabsf(imu.gyroRads[1]) > 0.08f ||
                    fabsf(imu.gyroRads[2]) > 0.08f)) {
        Serial.println(F("[WARN] gyro not near zero while still -> keep hand still & run 'gyrocal'"));
    }
    Serial.print(F("ADC mV/rad: "));
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        Serial.printf("%u:%.0fmV(%+.2f) ", i, mv[i], rad[i]);
    }
    Serial.println();
}

void rampSinglePulseUs(uint8_t idx, uint16_t fromUs, uint16_t toUs, uint32_t durationMs) {
    uint32_t steps = durationMs / RL_PERIOD_MS;
    if (steps < 1) steps = 1;
    for (uint32_t s = 1; s <= steps; ++s) {
        float t = float(s) / float(steps);
        uint16_t p = uint16_t(lroundf(float(fromUs) + t * (float(toUs) - float(fromUs))));
        gServos.writeSinglePulseUs(idx, p);
        vTaskDelay(pdMS_TO_TICKS(RL_PERIOD_MS));
    }
}

void runAutoCal(int singleIdx) {
    if (!gServos.isPcaOk()) {
        Serial.println(F("[AUTO_CAL] ERROR: PCA9685 not detected on I2C."));
        return;
    }
    gDiagStream = false;

    const uint8_t startCh = (singleIdx >= 0) ? uint8_t(singleIdx) : 0;
    const uint8_t endCh = (singleIdx >= 0) ? uint8_t(singleIdx) : (NUM_SERVOS - 1);

    Serial.printf("[AUTO_CAL] Soft-moving all servos to 90 deg (0.0 rad) first...\n");
    float zeros[NUM_SERVOS] = {0.0f};
    if (!gServos.softMoveToRad(zeros, SOFT_START_DURATION_MS)) {
        Serial.println(F("[AUTO_CAL] ERROR: failed soft-move."));
        return;
    }
    vTaskDelay(pdMS_TO_TICKS(300));

    bool allOk = true;
    for (uint8_t i = startCh; i <= endCh; ++i) {
        Serial.printf("[AUTO_CAL] Sweeping ch %u (%s)...\n", i, SERVO_NAMES[i]);
        float calRad[ServoCal::NUM_CAL_POINTS];
        float mvPoints[ServoCal::NUM_CAL_POINTS];
        uint16_t prevPulse = gServos.getLastPulsesUs()[i];

        for (uint8_t k = 0; k < ServoCal::NUM_CAL_POINTS; ++k) {
            float targetRad = CalibrationManager::CAL_TARGETS_RAD[k];
            uint16_t targetPulse = gCal.radToPulseUs(i, targetRad);
            rampSinglePulseUs(i, prevPulse, targetPulse, 360);
            prevPulse = targetPulse;

            vTaskDelay(pdMS_TO_TICKS(350));  // Let servo wiper stabilize
            mvPoints[k] = gSensors.readSingleServoMv(i, 16);
            calRad[k] = gCal.pulseUsToRad(i, targetPulse);

            Serial.printf("  pt%u: pulse=%4u us (rad=%+.3f) -> adc=%.1f mV\n",
                          k, targetPulse, calRad[k], mvPoints[k]);
        }

        // Return smoothly to 90 deg (0.0 rad)
        uint16_t zeroPulse = gCal.radToPulseUs(i, 0.0f);
        rampSinglePulseUs(i, prevPulse, zeroPulse, 360);
        vTaskDelay(pdMS_TO_TICKS(200));

        if (!gCal.setCalPoints(i, calRad, mvPoints)) {
            Serial.printf("[AUTO_CAL] FAIL on ch %u (%s): ADC not monotonic/span < 500 mV!\n",
                          i, SERVO_NAMES[i]);
            allOk = false;
        }
    }

    if (allOk) {
        if (gCal.save()) {
            Serial.println(F("[AUTO_CAL] PASS & SAVED to NVS Flash!"));
        } else {
            Serial.println(F("[AUTO_CAL] PASS but NVS save failed!"));
        }
        gCal.printSummary(Serial);
    } else {
        Serial.println(F("[AUTO_CAL] Completed with failures; check wiper wiring before saving."));
    }
}

uint8_t buildStatusFlags() {
    uint8_t flags = 0;
    if (gServos.isPcaOk()) flags |= STATUS_PCA_OK;
    if (gSensors.isImuOk()) flags |= STATUS_IMU_OK;
    if (gCal.isAllCalibrated()) flags |= STATUS_CALIBRATED;
    if (gServos.isPwmEnabled()) flags |= STATUS_PWM_ON;
    if (gServos.isWatchdogTripped()) flags |= STATUS_WDT_TRIP;
    if (gOverrunSticky) {
        flags |= STATUS_OVERRUN;
        gOverrunSticky = false;
    }
    return flags;
}

void sendStatePacket(uint8_t msgType) {
    TxStatePacket tx{};
    tx.msgType = msgType;
    tx.statusFlags = buildStatusFlags();
    tx.seq = ++gTxSeq;
    tx.tUs = uint32_t(esp_timer_get_time());

    ImuData imu = gSensors.getImuSnapshot();
    memcpy(tx.gravity, imu.gravity, sizeof(tx.gravity));
    memcpy(tx.gyroRads, imu.gyroRads, sizeof(tx.gyroRads));
    memcpy(tx.accG, imu.accG, sizeof(tx.accG));
    gSensors.readAllServosRad(gCal, tx.jposRad, nullptr);

    if (msgType == MSG_STATE_50HZ && gBinRadInit) {
        for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
            float delta = tx.jposRad[i] - gPrevBinRad[i];
            if (delta > MAX_BIN_RAD_STEP_20MS) tx.jposRad[i] = gPrevBinRad[i] + MAX_BIN_RAD_STEP_20MS;
            if (delta < -MAX_BIN_RAD_STEP_20MS) tx.jposRad[i] = gPrevBinRad[i] - MAX_BIN_RAD_STEP_20MS;
        }
    }
    memcpy(gPrevBinRad, tx.jposRad, sizeof(gPrevBinRad));
    gBinRadInit = true;

    gProtocol.sendTxPacket(tx);
}

void onModeChange(ProtoMode newMode) {
    gDiagStream = false;
    if (newMode == ProtoMode::BINARY) {
        gBinRadInit = false;
        gServos.clearWatchdogTrip();
        gNextControlUs = esp_timer_get_time() + int64_t(RL_PERIOD_MS) * 1000LL;
        sendStatePacket(MSG_ACK_STATUS);
    } else {
        gServos.emergencyStop(false);
        Serial.println(F("\n[MODE] Returned to ASCII mode (PWM OFF)."));
    }
}

void onBinaryCmd(const RxCmdPacket& cmd) {
    gBinRxLastSeq = cmd.seq;

    switch (cmd.cmdMode) {
        case CMD_ESTOP:
        case CMD_EXIT_ASCII:
            gServos.emergencyStop(false);
            break;

        case CMD_HOLD_HOME:
            gServos.feedWatchdog();
            gServos.writeAllRad(HOME_CTRL, true);
            break;

        case CMD_TRACK_RAD:
            gServos.feedWatchdog();
            gServos.writeAllRad(cmd.targetRad, true);
            break;

        default:
            break;
    }
}

void onAsciiCommand(const char* rawLine) {
    char buf[128];
    strncpy(buf, rawLine, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    char* cmd = strtok(buf, " \t");
    if (cmd == nullptr) return;

    if (strcasecmp(cmd, "help") == 0 || strcmp(cmd, "?") == 0) {
        printHelp();
    } else if (strcasecmp(cmd, "off") == 0 || strcasecmp(cmd, "stop") == 0 ||
               strcasecmp(cmd, "estop") == 0) {
        gDiagStream = false;
        gServos.emergencyStop(false);
        Serial.println(F("[OK] PCA9685 OE HIGH (all servos disabled)."));
    } else if (strcasecmp(cmd, "center") == 0 || strcmp(cmd, "90") == 0) {
        gDiagStream = false;
        float zeros[NUM_SERVOS] = {0.0f};
        Serial.println(F("[CENTER_90] Soft-moving all servos to 0.0 rad (90 deg)..."));
        if (gServos.softMoveToRad(zeros, SOFT_START_DURATION_MS)) {
            Serial.println(F("[CENTER_90] Holding 0.0 rad. Mount horns or run 'trim'."));
        } else {
            Serial.println(F("[CENTER_90] ERROR: PCA9685 write failed."));
        }
    } else if (strcasecmp(cmd, "home") == 0) {
        gDiagStream = false;
        Serial.println(F("[HOME] Soft-moving to HOME_CTRL standing pose..."));
        if (gServos.softMoveToRad(HOME_CTRL, SOFT_START_DURATION_MS)) {
            Serial.println(F("[HOME] Holding HOME_CTRL."));
        } else {
            Serial.println(F("[HOME] ERROR: PCA9685 write failed."));
        }
    } else if (strcasecmp(cmd, "gyrocal") == 0) {
        Serial.println(F("[IMU] Calibrating gyro bias (~1s, keep hand still)..."));
        if (gSensors.calibrateGyroBias(250)) {
            Serial.println(F("[IMU] Gyro bias & gravity orientation aligned."));
            printDiagSnapshot(false);
        } else {
            Serial.println(F("[IMU] ERROR: gyro calibration failed."));
        }
    } else if (strcasecmp(cmd, "diag") == 0) {
        char* arg = strtok(nullptr, " \t");
        if (arg != nullptr && strcasecmp(arg, "on") == 0) {
            gDiagStream = true;
            gLastDiagMs = 0;
            Serial.println(F("[DIAG] Live stream ON (type 'diag off' to stop)."));
        } else if (arg != nullptr && strcasecmp(arg, "off") == 0) {
            gDiagStream = false;
            Serial.println(F("[DIAG] Live stream OFF."));
        } else {
            printDiagSnapshot(true);
        }
    } else if (strcasecmp(cmd, "autocal") == 0) {
        char* arg = strtok(nullptr, " \t");
        int ch = -1;
        if (arg != nullptr) {
            ch = atoi(arg);
            if (ch < 0 || ch >= NUM_SERVOS) {
                Serial.println(F("Usage: autocal [0..7]"));
                return;
            }
        }
        runAutoCal(ch);
    } else if (strcasecmp(cmd, "calshow") == 0) {
        gCal.printSummary(Serial);
    } else if (strcasecmp(cmd, "calreset") == 0) {
        gCal.resetDefaults();
        gCal.save();
        Serial.println(F("[CAL] Reset to uncalibrated defaults & saved."));
        gCal.printSummary(Serial);
    } else if (strcasecmp(cmd, "trim") == 0) {
        char* a1 = strtok(nullptr, " \t");
        char* a2 = strtok(nullptr, " \t");
        if (!a1 || !a2) {
            Serial.println(F("Usage: trim <ch 0..7> <offset_us -300..300>"));
            return;
        }
        int ch = atoi(a1);
        int off = atoi(a2);
        if (ch >= 0 && ch < NUM_SERVOS && gCal.setZeroOffsetUs(uint8_t(ch), int16_t(off))) {
            gCal.save();
            Serial.printf("[TRIM] ch %d zero_us = %u (saved to NVS).\n",
                          ch, gCal.get(uint8_t(ch)).pulseZeroUs);
        } else {
            Serial.println(F("[TRIM] Invalid channel or offset (-300..300)."));
        }
    } else if (strcasecmp(cmd, "limit") == 0) {
        char* a1 = strtok(nullptr, " \t");
        char* a2 = strtok(nullptr, " \t");
        char* a3 = strtok(nullptr, " \t");
        if (!a1 || !a2 || !a3) {
            Serial.println(F("Usage: limit <ch 0..7> <min_us> <max_us>"));
            return;
        }
        int ch = atoi(a1);
        int mn = atoi(a2);
        int mx = atoi(a3);
        if (ch >= 0 && ch < NUM_SERVOS && mn >= 0 && mx >= 0 &&
            gCal.setLimitsUs(uint8_t(ch), uint16_t(mn), uint16_t(mx))) {
            gCal.save();
            Serial.printf("[LIMIT] ch %d limits = [%u, %u] us (saved to NVS).\n",
                          ch, gCal.get(uint8_t(ch)).pulseMinUs, gCal.get(uint8_t(ch)).pulseMaxUs);
        } else {
            Serial.println(F("[LIMIT] Invalid channel or limits (500..2500, min+200<=max)."));
        }
    } else if (strcasecmp(cmd, "move") == 0) {
        char* a1 = strtok(nullptr, " \t");
        char* a2 = strtok(nullptr, " \t");
        if (!a1 || !a2) {
            Serial.println(F("Usage: move <ch 0..7> <rad>"));
            return;
        }
        int ch = atoi(a1);
        float rad = strtof(a2, nullptr);
        if (ch >= 0 && ch < NUM_SERVOS && isfinite(rad)) {
            uint16_t p = gCal.radToPulseUs(uint8_t(ch), rad);
            gServos.writeSinglePulseUs(uint8_t(ch), p);
            Serial.printf("[MOVE] ch %d -> %+.3f rad (%u us)\n", ch, rad, p);
        } else {
            Serial.println(F("[MOVE] Invalid arguments."));
        }
    } else {
        Serial.printf("Unknown command '%s'. Type 'help'.\n", cmd);
    }
}

void imuTask(void* /*arg*/) {
    TickType_t lastWake = xTaskGetTickCount();
    const TickType_t periodTicks = pdMS_TO_TICKS(IMU_PERIOD_MS);  // 5 ms = 200 Hz
    for (;;) {
        vTaskDelayUntil(&lastWake, periodTicks);
        gSensors.updateAdc200Hz();
        gSensors.updateImu200Hz();
    }
}

}  // namespace

void setup() {
    // Safety first: ensure PCA9685 outputs stay disabled during boot
    pinMode(PIN_PCA9685_OE, OUTPUT);
    digitalWrite(PIN_PCA9685_OE, HIGH);

    Serial.begin(SERIAL_BAUD);
    delay(100);

    gI2cMutex = xSemaphoreCreateMutex();
    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL, I2C_FREQ_HZ);

    gCal.begin();
    bool pcaOk = gServos.begin(gI2cMutex, &gCal, &gSensors);
    bool imuOk = gSensors.begin(gI2cMutex);

    gProtocol.begin(Serial, onAsciiCommand, onBinaryCmd, onModeChange);

    Serial.println();
    Serial.println(F("=================================================="));
    Serial.println(F("  AmazingHand ESP32-S3-WROOM-1 Sim-to-Real Bridge "));
    Serial.println(F("=================================================="));
    Serial.printf("PCA9685 (0x%02X): %s | GY-521 (0x%02X ID=0x%02X): %s | NVS Cal: %s\n",
                  PCA9685_I2C_ADDR, pcaOk ? "OK" : "FAIL",
                  MPU6050_I2C_ADDR, gSensors.getWhoAmI(), imuOk ? "OK" : "FAIL",
                  gCal.isAllCalibrated() ? "READY" : "DEFAULT (run autocal)");

    if (imuOk) {
        Serial.println(F("[BOOT] Zeroing gyro bias (0.8s, keep still)..."));
        gSensors.calibrateGyroBias(200);
        float bias[3];
        gSensors.getGyroBias(bias);
        Serial.printf("[BOOT] Gyro bias=[%+.3f,%+.3f,%+.3f] span=%.3f rad/s -> 200 Hz filter OK.\n",
                      bias[0], bias[1], bias[2], gSensors.getLastCalSpanRads());
        if (gSensors.getLastCalSpanRads() > 0.25f) {
            Serial.println(F("[WARN] Hand moved during boot gyrocal! Place still & run 'gyrocal'."));
        }
    }

    // Launch deterministic 200 Hz IMU task (priority 3)
    xTaskCreate(imuTask, "imu_200hz", 4096, nullptr, 3, nullptr);

    gNextControlUs = esp_timer_get_time() + int64_t(RL_PERIOD_MS) * 1000LL;
    printHelp();
}

void loop() {
    // Poll incoming serial bytes at ~1 kHz so RX -> PCA9685 latency stays < 7 ms
    gProtocol.poll();
    gServos.checkWatchdog();

    const int64_t nowUs = esp_timer_get_time();

    if (gProtocol.getMode() == ProtoMode::BINARY) {
        if (nowUs >= gNextControlUs) {
            if (nowUs - gNextControlUs > int64_t(RL_PERIOD_MS) * 1000LL) {
                gOverrunSticky = true;
                gNextControlUs = nowUs + int64_t(RL_PERIOD_MS) * 1000LL;
            } else {
                gNextControlUs += int64_t(RL_PERIOD_MS) * 1000LL;
            }
            sendStatePacket(MSG_STATE_50HZ);
        }
    } else {
        // Keep schedule aligned even while idle in ASCII mode
        if (nowUs >= gNextControlUs) {
            gNextControlUs = nowUs + int64_t(RL_PERIOD_MS) * 1000LL;
        }
        if (gDiagStream && uint32_t(millis() - gLastDiagMs) >= 200UL) {
            gLastDiagMs = millis();
            printDiagSnapshot(false);
        }
    }

    vTaskDelay(pdMS_TO_TICKS(1));
}
