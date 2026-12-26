#pragma once

#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include "calibration.h"
#include "config_pins.h"

struct ImuData {
    float gravity[3];   // world [0,0,-1] in IMU frame (unit length, Mahony 6-DOF)
    float gyroRads[3];  // (-gyro_raw) - gyro_bias [rad/s]
    float accG[3];      // (-acc_raw) [g]
    int64_t sampleUs;
    uint32_t sampleCount;
    bool valid;
};

class SensorManager {
public:
    bool begin(SemaphoreHandle_t i2cMutex);

    // Calibrate stationary gyro bias and align Mahony quaternion directly to accel gravity
    bool calibrateGyroBias(uint16_t samples = 200);

    // Called deterministically at 200 Hz from dedicated FreeRTOS task
    void updateImu200Hz();
    void updateAdc200Hz();

    // Thread-safe copy of latest filtered IMU snapshot for 50 Hz RL loop
    ImuData getImuSnapshot() const;
    void getGyroBias(float outBias[3]) const;
    float getLastCalSpanRads() const { return lastCalSpanRads_; }

    // Thread-safe check of IMU connection & clone ID
    bool isImuOk() const { return imuOk_; }
    uint8_t getWhoAmI() const { return whoAmI_; }

    // Servo feedback ADC reads (200 Hz time-diverse 5-pt order-statistic filter)
    void readAllServosMv(float outMv[NUM_SERVOS]) const;
    void readAllServosRad(const CalibrationManager& cal, float outRad[NUM_SERVOS],
                          float* optOutMv = nullptr) const;
    float readSingleServoMv(uint8_t idx, uint8_t oversample = 9) const;

    // Diagnostic helper: I2C bus probe
    bool probeI2cDevice(uint8_t addr) const;

private:
    SemaphoreHandle_t i2cMutex_ = nullptr;
    mutable portMUX_TYPE spinlock_ = portMUX_INITIALIZER_UNLOCKED;

    bool imuOk_ = false;
    volatile bool calibrating_ = false;
    uint8_t whoAmI_ = 0;

    // Stationary gyro bias in MuJoCo-signed frame (gyro * sign - bias = 0 at rest)
    float gyroBias_[3] = {0.0f, 0.0f, 0.0f};
    float lastCalSpanRads_ = 0.0f;

    // Mahony 6-DOF quaternion (R(q) maps IMU body -> world; world +Z in body = R^T * [0,0,1])
    float q0_ = 1.0f;
    float q1_ = 0.0f;
    float q2_ = 0.0f;
    float q3_ = 0.0f;
    float integralFB_[3] = {0.0f, 0.0f, 0.0f};
    int64_t lastImuUs_ = 0;

    ImuData latest_{};

    static constexpr uint8_t ADC_WIN_LEN = 5;
    float adcRing_[NUM_SERVOS][ADC_WIN_LEN] = {};
    float adcFilteredMv_[NUM_SERVOS] = {};
    uint8_t adcRingIdx_ = 0;
    uint8_t adcPrimedCount_ = 0;

    bool readRawImu(int16_t& ax, int16_t& ay, int16_t& az,
                    int16_t& gx, int16_t& gy, int16_t& gz);
    bool i2cWriteReg(uint8_t addr, uint8_t reg, uint8_t val);
    bool i2cReadBytes(uint8_t addr, uint8_t reg, uint8_t* buf, size_t len);
    void initQuatFromAccel(float ax, float ay, float az);
    void updateMahony(float gx, float gy, float gz, float ax, float ay, float az, float dt);
};
