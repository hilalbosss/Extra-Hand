#include "servo_driver.h"

#include <Wire.h>
#include <math.h>

bool ServoDriver::begin(SemaphoreHandle_t i2cMutex, const CalibrationManager* cal,
                        const SensorManager* sensors) {
    i2cMutex_ = i2cMutex;
    cal_ = cal;
    sensors_ = sensors;

    // Force OE HIGH immediately so PCA9685 stays disabled before initialization
    pinMode(PIN_PCA9685_OE, OUTPUT);
    digitalWrite(PIN_PCA9685_OE, HIGH);
    pwmEnabled_ = false;
    watchdogArmed_ = false;
    watchdogTripped_ = false;

    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        lastCmdRad_[i] = 0.0f;
        lastPulseUs_[i] = cal_ ? cal_->get(i).pulseZeroUs : DEFAULT_PULSE_ZERO_US;
    }

    if (i2cMutex_ == nullptr || xSemaphoreTake(i2cMutex_, pdMS_TO_TICKS(50)) != pdTRUE) {
        pcaOk_ = false;
        return false;
    }

    Wire.beginTransmission(PCA9685_I2C_ADDR);
    uint8_t err = Wire.endTransmission(true);
    if (err != 0) {
        xSemaphoreGive(i2cMutex_);
        pcaOk_ = false;
        return false;
    }

    pwm_.begin();
    pwm_.setOscillatorFrequency(PCA9685_OSC_HZ);
    pwm_.setPWMFreq(SERVO_PWM_FREQ_HZ);
    xSemaphoreGive(i2cMutex_);

    pcaOk_ = true;
    return true;
}

void ServoDriver::enableOutput(bool enable, bool armWatchdog) {
    if (!enable || !pcaOk_) {
        digitalWrite(PIN_PCA9685_OE, HIGH);
        pwmEnabled_ = false;
        watchdogArmed_ = false;
        return;
    }
    watchdogTripped_ = false;
    watchdogArmed_ = armWatchdog;
    lastFeedMs_ = millis();
    digitalWrite(PIN_PCA9685_OE, LOW);
    pwmEnabled_ = true;
}

void ServoDriver::emergencyStop(bool dueToWatchdog) {
    digitalWrite(PIN_PCA9685_OE, HIGH);
    pwmEnabled_ = false;
    watchdogArmed_ = false;
    if (dueToWatchdog) {
        watchdogTripped_ = true;
    }
}

void ServoDriver::feedWatchdog() {
    lastFeedMs_ = millis();
    watchdogTripped_ = false;
}

void ServoDriver::checkWatchdog() {
    if (pwmEnabled_ && watchdogArmed_) {
        if (uint32_t(millis() - lastFeedMs_) > WATCHDOG_TIMEOUT_MS) {
            emergencyStop(true);
        }
    }
}

bool ServoDriver::writeAllPulseUs(const uint16_t pulsesUs[NUM_SERVOS], bool armWatchdog) {
    if (!pcaOk_ || i2cMutex_ == nullptr) return false;

    uint16_t safePulses[NUM_SERVOS];
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        uint16_t p = pulsesUs[i];
        if (cal_ != nullptr) {
            const ServoCal& c = cal_->get(i);
            if (p < c.pulseMinUs) p = c.pulseMinUs;
            if (p > c.pulseMaxUs) p = c.pulseMaxUs;
        }
        if (p < ABS_PULSE_MIN_US) p = ABS_PULSE_MIN_US;
        if (p > ABS_PULSE_MAX_US) p = ABS_PULSE_MAX_US;
        safePulses[i] = p;
    }

    if (xSemaphoreTake(i2cMutex_, pdMS_TO_TICKS(10)) != pdTRUE) {
        return false;
    }
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        pwm_.writeMicroseconds(SERVO_PCA_CHANNELS[i], safePulses[i]);
        lastPulseUs_[i] = safePulses[i];
        if (cal_ != nullptr) {
            lastCmdRad_[i] = cal_->pulseUsToRad(i, safePulses[i]);
        }
    }
    xSemaphoreGive(i2cMutex_);

    // Enable OE after all channels are updated so outputs never glitch stale PWM
    enableOutput(true, armWatchdog);
    return true;
}

bool ServoDriver::writeAllRad(const float targetRad[NUM_SERVOS], bool armWatchdog) {
    if (cal_ == nullptr) return false;
    uint16_t pulses[NUM_SERVOS];
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        float r = targetRad[i];
        if (!isfinite(r)) {
            r = lastCmdRad_[i];
        }
        pulses[i] = cal_->radToPulseUs(i, r);
    }
    return writeAllPulseUs(pulses, armWatchdog);
}

bool ServoDriver::writeSinglePulseUs(uint8_t idx, uint16_t pulseUs) {
    if (!pcaOk_ || idx >= NUM_SERVOS || i2cMutex_ == nullptr) return false;

    uint16_t p = pulseUs;
    if (cal_ != nullptr) {
        const ServoCal& c = cal_->get(idx);
        if (p < c.pulseMinUs) p = c.pulseMinUs;
        if (p > c.pulseMaxUs) p = c.pulseMaxUs;
    }
    if (p < ABS_PULSE_MIN_US) p = ABS_PULSE_MIN_US;
    if (p > ABS_PULSE_MAX_US) p = ABS_PULSE_MAX_US;

    if (xSemaphoreTake(i2cMutex_, pdMS_TO_TICKS(10)) != pdTRUE) {
        return false;
    }
    pwm_.writeMicroseconds(SERVO_PCA_CHANNELS[idx], p);
    xSemaphoreGive(i2cMutex_);

    lastPulseUs_[idx] = p;
    if (cal_ != nullptr) {
        lastCmdRad_[idx] = cal_->pulseUsToRad(idx, p);
    }
    enableOutput(true, false);
    return true;
}

bool ServoDriver::softMoveToRad(const float targetRad[NUM_SERVOS], uint32_t durationMs) {
    if (!pcaOk_ || cal_ == nullptr) return false;

    float startRad[NUM_SERVOS];
    if (pwmEnabled_) {
        for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
            startRad[i] = lastCmdRad_[i];
        }
    } else if (sensors_ != nullptr) {
        sensors_->readAllServosRad(*cal_, startRad, nullptr);
        for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
            if (!isfinite(startRad[i])) startRad[i] = 0.0f;
            if (startRad[i] < JOINT_MIN_RAD) startRad[i] = JOINT_MIN_RAD;
            if (startRad[i] > JOINT_MAX_RAD) startRad[i] = JOINT_MAX_RAD;
        }
    } else {
        for (uint8_t i = 0; i < NUM_SERVOS; ++i) startRad[i] = 0.0f;
    }

    uint32_t steps = durationMs / RL_PERIOD_MS;
    if (steps < 1) steps = 1;

    float interp[NUM_SERVOS];
    for (uint32_t s = 1; s <= steps; ++s) {
        float t = float(s) / float(steps);
        float alpha = 0.5f * (1.0f - cosf(3.14159265359f * t));
        for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
            float dst = isfinite(targetRad[i]) ? targetRad[i] : startRad[i];
            if (dst < JOINT_MIN_RAD) dst = JOINT_MIN_RAD;
            if (dst > JOINT_MAX_RAD) dst = JOINT_MAX_RAD;
            interp[i] = startRad[i] + alpha * (dst - startRad[i]);
        }
        if (!writeAllRad(interp, false)) return false;
        vTaskDelay(pdMS_TO_TICKS(RL_PERIOD_MS));
    }
    return true;
}
