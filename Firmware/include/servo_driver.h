#pragma once

#include <Adafruit_PWMServoDriver.h>
#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include "calibration.h"
#include "config_pins.h"
#include "sensors.h"

class ServoDriver {
public:
    bool begin(SemaphoreHandle_t i2cMutex, const CalibrationManager* cal,
               const SensorManager* sensors);

    void enableOutput(bool enable, bool armWatchdog = false);
    void emergencyStop(bool dueToWatchdog = false);

    bool writeAllPulseUs(const uint16_t pulsesUs[NUM_SERVOS], bool armWatchdog = false);
    bool writeAllRad(const float targetRad[NUM_SERVOS], bool armWatchdog = false);
    bool writeSinglePulseUs(uint8_t idx, uint16_t pulseUs);

    // Smooth raised-cosine transition for benchtop ASCII commands (center, home, cal prep)
    bool softMoveToRad(const float targetRad[NUM_SERVOS], uint32_t durationMs = SOFT_START_DURATION_MS);

    void feedWatchdog();
    void checkWatchdog();

    bool isPcaOk() const { return pcaOk_; }
    bool isPwmEnabled() const { return pwmEnabled_; }
    bool isWatchdogTripped() const { return watchdogTripped_; }
    void clearWatchdogTrip() { watchdogTripped_ = false; }
    const uint16_t* getLastPulsesUs() const { return lastPulseUs_; }
    const float* getLastCmdRad() const { return lastCmdRad_; }

private:
    Adafruit_PWMServoDriver pwm_{PCA9685_I2C_ADDR, Wire};
    SemaphoreHandle_t i2cMutex_ = nullptr;
    const CalibrationManager* cal_ = nullptr;
    const SensorManager* sensors_ = nullptr;

    bool pcaOk_ = false;
    bool pwmEnabled_ = false;
    bool watchdogArmed_ = false;
    bool watchdogTripped_ = false;
    uint32_t lastFeedMs_ = 0;

    uint16_t lastPulseUs_[NUM_SERVOS] = {0};
    float lastCmdRad_[NUM_SERVOS] = {0.0f};
};
