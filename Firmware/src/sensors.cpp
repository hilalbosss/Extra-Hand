#include "sensors.h"

#include <Wire.h>
#include <esp_timer.h>
#include <math.h>
#include <string.h>

namespace {
constexpr uint8_t REG_SMPLRT_DIV = 0x19;
constexpr uint8_t REG_CONFIG = 0x1A;
constexpr uint8_t REG_GYRO_CONFIG = 0x1B;
constexpr uint8_t REG_ACCEL_CONFIG = 0x1C;
constexpr uint8_t REG_ACCEL_XOUT_H = 0x3B;
constexpr uint8_t REG_PWR_MGMT_1 = 0x6B;
constexpr uint8_t REG_WHO_AM_I = 0x75;

// FS_SEL = 1 (+/-500 deg/s -> 65.5 LSB/(deg/s)), AFS_SEL = 1 (+/-4 g -> 8192 LSB/g)
constexpr float GYRO_RADS_PER_LSB = (3.14159265359f / 180.0f) / 65.5f;
constexpr float ACCEL_G_PER_LSB = 1.0f / 8192.0f;

// Mahony PI gains for 200 Hz fusion
constexpr float MAHONY_TWO_KP = 3.0f;   // Kp = 1.5
constexpr float MAHONY_TWO_KI = 0.05f;  // Ki = 0.025

void sortFloatsAsc(float* arr, uint8_t n) {
    for (uint8_t i = 1; i < n; ++i) {
        float key = arr[i];
        int j = int(i) - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}
}  // namespace

bool SensorManager::begin(SemaphoreHandle_t i2cMutex) {
    i2cMutex_ = i2cMutex;

    // Configure ESP32-S3 ADC1 pins & prime 200 Hz phase-diverse sag-rejection buffer
    analogReadResolution(12);
    analogSetAttenuation(ADC_11db);
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        pinMode(SERVO_ADC_PINS[i], INPUT);
    }
    adcRingIdx_ = 0;
    adcPrimedCount_ = 0;
    for (uint8_t k = 0; k < ADC_WIN_LEN; ++k) {
        updateAdc200Hz();
        delay(4);
    }

    uint8_t id = 0;
    if (!i2cReadBytes(MPU6050_I2C_ADDR, REG_WHO_AM_I, &id, 1)) {
        imuOk_ = false;
        whoAmI_ = 0;
        return false;
    }
    whoAmI_ = id;
    // Accept genuine MPU6050 (0x68) and known clones (0x70, 0x71, 0x72)
    if (id != 0x68 && id != 0x70 && id != 0x71 && id != 0x72) {
        imuOk_ = false;
        return false;
    }

    bool ok = true;
    ok &= i2cWriteReg(MPU6050_I2C_ADDR, REG_PWR_MGMT_1, 0x01);  // Wake up, PLL X-gyro
    delay(120);  // Allow clone 0x72 oscillator/charge-pump settle before config
    ok &= i2cWriteReg(MPU6050_I2C_ADDR, REG_CONFIG, 0x02);        // DLPF ~94/98 Hz (1 kHz base)
    ok &= i2cWriteReg(MPU6050_I2C_ADDR, REG_SMPLRT_DIV, 0x04);    // 1000 / (1+4) = 200 Hz
    ok &= i2cWriteReg(MPU6050_I2C_ADDR, REG_GYRO_CONFIG, 0x08);   // +/-500 deg/s
    ok &= i2cWriteReg(MPU6050_I2C_ADDR, REG_ACCEL_CONFIG, 0x08);  // +/-4 g
    delay(150);  // Allow DLPF & gyro sensing pipeline to stabilize before sampling

    imuOk_ = ok;
    lastImuUs_ = esp_timer_get_time();

    taskENTER_CRITICAL(&spinlock_);
    memset(&latest_, 0, sizeof(latest_));
    latest_.gravity[2] = -1.0f;
    latest_.accG[2] = 1.0f;
    latest_.valid = ok;
    taskEXIT_CRITICAL(&spinlock_);

    return imuOk_;
}

bool SensorManager::calibrateGyroBias(uint16_t samples) {
    if (!imuOk_ || samples == 0) return false;

    calibrating_ = true;
    vTaskDelay(pdMS_TO_TICKS(15));  // Let any in-flight 200 Hz read finish

    // Discard initial dummy reads so fresh register/FIFO samples settle
    for (uint8_t d = 0; d < 20; ++d) {
        int16_t ax, ay, az, gx, gy, gz;
        readRawImu(ax, ay, az, gx, gy, gz);
        vTaskDelay(pdMS_TO_TICKS(4));
    }

    double sumGx = 0.0, sumGy = 0.0, sumGz = 0.0;
    double sumAx = 0.0, sumAy = 0.0, sumAz = 0.0;
    float minG[3] = {1e6f, 1e6f, 1e6f};
    float maxG[3] = {-1e6f, -1e6f, -1e6f};
    uint16_t validCount = 0;

    for (uint16_t i = 0; i < samples; ++i) {
        int16_t ax, ay, az, gx, gy, gz;
        if (readRawImu(ax, ay, az, gx, gy, gz)) {
            float sax = float(ax) * ACCEL_G_PER_LSB * IMU_ACC_SIGN[0];
            float say = float(ay) * ACCEL_G_PER_LSB * IMU_ACC_SIGN[1];
            float saz = float(az) * ACCEL_G_PER_LSB * IMU_ACC_SIGN[2];
            float sgx = float(gx) * GYRO_RADS_PER_LSB * IMU_GYRO_SIGN[0];
            float sgy = float(gy) * GYRO_RADS_PER_LSB * IMU_GYRO_SIGN[1];
            float sgz = float(gz) * GYRO_RADS_PER_LSB * IMU_GYRO_SIGN[2];

            sumAx += double(sax);
            sumAy += double(say);
            sumAz += double(saz);
            sumGx += double(sgx);
            sumGy += double(sgy);
            sumGz += double(sgz);

            float sg[3] = {sgx, sgy, sgz};
            for (int k = 0; k < 3; ++k) {
                if (sg[k] < minG[k]) minG[k] = sg[k];
                if (sg[k] > maxG[k]) maxG[k] = sg[k];
            }
            validCount++;
        }
        vTaskDelay(pdMS_TO_TICKS(4));
    }

    if (validCount < samples / 2) {
        calibrating_ = false;
        return false;
    }

    float maxSpan = 0.0f;
    for (int k = 0; k < 3; ++k) {
        float span = maxG[k] - minG[k];
        if (span > maxSpan) maxSpan = span;
    }
    lastCalSpanRads_ = maxSpan;

    float inv = 1.0f / float(validCount);
    float meanAx = float(sumAx) * inv;
    float meanAy = float(sumAy) * inv;
    float meanAz = float(sumAz) * inv;

    taskENTER_CRITICAL(&spinlock_);
    gyroBias_[0] = float(sumGx) * inv;
    gyroBias_[1] = float(sumGy) * inv;
    gyroBias_[2] = float(sumGz) * inv;
    integralFB_[0] = 0.0f;
    integralFB_[1] = 0.0f;
    integralFB_[2] = 0.0f;
    initQuatFromAccel(meanAx, meanAy, meanAz);

    // Sync latest snapshot immediately so callers reading right after gyrocal see 0.000
    const float vUpX = 2.0f * (q1_ * q3_ - q0_ * q2_);
    const float vUpY = 2.0f * (q0_ * q1_ + q2_ * q3_);
    const float vUpZ = q0_ * q0_ - q1_ * q1_ - q2_ * q2_ + q3_ * q3_;
    latest_.gravity[0] = -vUpX;
    latest_.gravity[1] = -vUpY;
    latest_.gravity[2] = -vUpZ;
    latest_.gyroRads[0] = 0.0f;
    latest_.gyroRads[1] = 0.0f;
    latest_.gyroRads[2] = 0.0f;
    latest_.accG[0] = meanAx;
    latest_.accG[1] = meanAy;
    latest_.accG[2] = meanAz;
    latest_.sampleUs = esp_timer_get_time();
    latest_.valid = true;

    lastImuUs_ = latest_.sampleUs;
    taskEXIT_CRITICAL(&spinlock_);
    calibrating_ = false;
    return true;
}

void SensorManager::updateImu200Hz() {
    if (!imuOk_ || calibrating_) return;

    int16_t rawAx, rawAy, rawAz, rawGx, rawGy, rawGz;
    int64_t nowUs = esp_timer_get_time();
    if (!readRawImu(rawAx, rawAy, rawAz, rawGx, rawGy, rawGz)) {
        return;
    }

    // Verified R_z(180 deg) polarity alignment vs MuJoCo imu site: (-1, -1, +1)
    const float ax = float(rawAx) * ACCEL_G_PER_LSB * IMU_ACC_SIGN[0];
    const float ay = float(rawAy) * ACCEL_G_PER_LSB * IMU_ACC_SIGN[1];
    const float az = float(rawAz) * ACCEL_G_PER_LSB * IMU_ACC_SIGN[2];

    float gx = float(rawGx) * GYRO_RADS_PER_LSB * IMU_GYRO_SIGN[0];
    float gy = float(rawGy) * GYRO_RADS_PER_LSB * IMU_GYRO_SIGN[1];
    float gz = float(rawGz) * GYRO_RADS_PER_LSB * IMU_GYRO_SIGN[2];

    taskENTER_CRITICAL(&spinlock_);
    gx -= gyroBias_[0];
    gy -= gyroBias_[1];
    gz -= gyroBias_[2];

    float dt = float(nowUs - lastImuUs_) * 1e-6f;
    lastImuUs_ = nowUs;
    if (dt < 0.0005f || dt > 0.05f) {
        dt = float(IMU_PERIOD_MS) * 1e-3f;
    }

    updateMahony(gx, gy, gz, ax, ay, az, dt);

    // world +Z expressed in IMU frame: v_up = R(q)^T * [0, 0, 1]
    // MuJoCo HandEnv gravity = -imu_xmat_row2 = -v_up
    const float vUpX = 2.0f * (q1_ * q3_ - q0_ * q2_);
    const float vUpY = 2.0f * (q0_ * q1_ + q2_ * q3_);
    const float vUpZ = q0_ * q0_ - q1_ * q1_ - q2_ * q2_ + q3_ * q3_;

    latest_.gravity[0] = -vUpX;
    latest_.gravity[1] = -vUpY;
    latest_.gravity[2] = -vUpZ;
    latest_.gyroRads[0] = gx;
    latest_.gyroRads[1] = gy;
    latest_.gyroRads[2] = gz;
    latest_.accG[0] = ax;
    latest_.accG[1] = ay;
    latest_.accG[2] = az;
    latest_.sampleUs = nowUs;
    latest_.sampleCount++;
    latest_.valid = true;
    taskEXIT_CRITICAL(&spinlock_);
}

ImuData SensorManager::getImuSnapshot() const {
    ImuData snap{};
    taskENTER_CRITICAL(&spinlock_);
    snap = latest_;
    taskEXIT_CRITICAL(&spinlock_);
    return snap;
}

void SensorManager::getGyroBias(float outBias[3]) const {
    taskENTER_CRITICAL(&spinlock_);
    outBias[0] = gyroBias_[0];
    outBias[1] = gyroBias_[1];
    outBias[2] = gyroBias_[2];
    taskEXIT_CRITICAL(&spinlock_);
}

void SensorManager::initQuatFromAccel(float ax, float ay, float az) {
    float norm = sqrtf(ax * ax + ay * ay + az * az);
    if (norm < 1e-3f) {
        q0_ = 1.0f;
        q1_ = q2_ = q3_ = 0.0f;
        return;
    }
    ax /= norm;
    ay /= norm;
    az /= norm;

    // Exact shortest-arc quaternion giving R(q)^T * [0,0,1] = [ax, ay, az]
    if (az > -0.9995f) {
        float w = 1.0f + az;
        float x = ay;
        float y = -ax;
        float z = 0.0f;
        float qNorm = sqrtf(w * w + x * x + y * y);
        q0_ = w / qNorm;
        q1_ = x / qNorm;
        q2_ = y / qNorm;
        q3_ = z;
    } else {
        q0_ = 0.0f;
        q1_ = 1.0f;
        q2_ = 0.0f;
        q3_ = 0.0f;
    }
}

void SensorManager::updateMahony(float gx, float gy, float gz,
                                 float ax, float ay, float az, float dt) {
    float normSq = ax * ax + ay * ay + az * az;
    // Apply accelerometer feedback only near 1g so foot impacts don't distort gravity
    if (normSq > 0.16f && normSq < 4.0f) {
        float invNorm = 1.0f / sqrtf(normSq);
        float anx = ax * invNorm;
        float any = ay * invNorm;
        float anz = az * invNorm;

        // Estimated world +Z direction in IMU frame
        float vx = 2.0f * (q1_ * q3_ - q0_ * q2_);
        float vy = 2.0f * (q0_ * q1_ + q2_ * q3_);
        float vz = q0_ * q0_ - q1_ * q1_ - q2_ * q2_ + q3_ * q3_;

        // Error e = a_norm x v_up
        float ex = (any * vz - anz * vy);
        float ey = (anz * vx - anx * vz);
        float ez = (anx * vy - any * vx);

        if (MAHONY_TWO_KI > 0.0f) {
            integralFB_[0] += MAHONY_TWO_KI * ex * dt;
            integralFB_[1] += MAHONY_TWO_KI * ey * dt;
            integralFB_[2] += MAHONY_TWO_KI * ez * dt;
            gx += integralFB_[0];
            gy += integralFB_[1];
            gz += integralFB_[2];
        }
        gx += MAHONY_TWO_KP * ex;
        gy += MAHONY_TWO_KP * ey;
        gz += MAHONY_TWO_KP * ez;
    }

    // Quaternion integration: qDot = 0.5 * q (x) (0, gx, gy, gz)
    float halfDt = 0.5f * dt;
    float dq0 = (-q1_ * gx - q2_ * gy - q3_ * gz) * halfDt;
    float dq1 = (q0_ * gx + q2_ * gz - q3_ * gy) * halfDt;
    float dq2 = (q0_ * gy - q1_ * gz + q3_ * gx) * halfDt;
    float dq3 = (q0_ * gz + q1_ * gy - q2_ * gx) * halfDt;

    q0_ += dq0;
    q1_ += dq1;
    q2_ += dq2;
    q3_ += dq3;

    float qNormSq = q0_ * q0_ + q1_ * q1_ + q2_ * q2_ + q3_ * q3_;
    if (!isfinite(qNormSq) || qNormSq < 1e-6f) {
        initQuatFromAccel(ax, ay, az);
        return;
    }
    float invQNorm = 1.0f / sqrtf(qNormSq);
    q0_ *= invQNorm;
    q1_ *= invQNorm;
    q2_ *= invQNorm;
    q3_ *= invQNorm;
}

void SensorManager::updateAdc200Hz() {
    float nextFiltered[NUM_SERVOS];

    // Spread 5 samples across 20 ms (1 sample per 5 ms) and select sorted[3] out of 5:
    // rejects up to 3 downward 5V motor-PWM sag dips AND 1 upward EMI glitch.
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        uint8_t pin = SERVO_ADC_PINS[i];
        uint32_t rawMv = (uint32_t(analogReadMilliVolts(pin)) + uint32_t(analogReadMilliVolts(pin))) >> 1;
        float sampleMv = float(rawMv);

        if (adcPrimedCount_ == 0) {
            for (uint8_t k = 0; k < ADC_WIN_LEN; ++k) {
                adcRing_[i][k] = sampleMv;
            }
            nextFiltered[i] = sampleMv;
        } else {
            adcRing_[i][adcRingIdx_] = sampleMv;
            float sorted[ADC_WIN_LEN];
            memcpy(sorted, adcRing_[i], sizeof(sorted));
            sortFloatsAsc(sorted, ADC_WIN_LEN);
            nextFiltered[i] = sorted[3];
        }
    }

    adcRingIdx_ = uint8_t((adcRingIdx_ + 1U) % ADC_WIN_LEN);
    if (adcPrimedCount_ < ADC_WIN_LEN) {
        adcPrimedCount_++;
    }

    taskENTER_CRITICAL(&spinlock_);
    memcpy(adcFilteredMv_, nextFiltered, sizeof(adcFilteredMv_));
    taskEXIT_CRITICAL(&spinlock_);
}

float SensorManager::readSingleServoMv(uint8_t idx, uint8_t oversample) const {
    if (idx >= NUM_SERVOS || oversample == 0) return 0.0f;
    static constexpr uint8_t MAX_SAMPLES = 25;
    uint8_t n = (oversample > MAX_SAMPLES) ? MAX_SAMPLES : oversample;
    float buf[MAX_SAMPLES];
    uint8_t pin = SERVO_ADC_PINS[idx];
    for (uint8_t k = 0; k < n; ++k) {
        buf[k] = float(analogReadMilliVolts(pin));
        if (n >= 5 && k + 1 < n) {
            delay(1);  // Time-spread across PWM pulses during AUTO_CAL settling
        }
    }
    sortFloatsAsc(buf, n);
    // 60th percentile rejects negative 5V sag pulses while trimming top EMI spikes
    uint8_t pick = (n >= 5) ? uint8_t((uint16_t(n) * 3U) / 5U) : uint8_t(n / 2U);
    return buf[pick];
}

void SensorManager::readAllServosMv(float outMv[NUM_SERVOS]) const {
    if (adcPrimedCount_ > 0) {
        taskENTER_CRITICAL(&spinlock_);
        memcpy(outMv, adcFilteredMv_, sizeof(float) * NUM_SERVOS);
        taskEXIT_CRITICAL(&spinlock_);
        return;
    }
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        outMv[i] = readSingleServoMv(i, 5);
    }
}

void SensorManager::readAllServosRad(const CalibrationManager& cal, float outRad[NUM_SERVOS],
                                     float* optOutMv) const {
    float mvs[NUM_SERVOS];
    readAllServosMv(mvs);
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        if (optOutMv != nullptr) optOutMv[i] = mvs[i];
        outRad[i] = cal.mvToRad(i, mvs[i]);
    }
}

bool SensorManager::readRawImu(int16_t& ax, int16_t& ay, int16_t& az,
                               int16_t& gx, int16_t& gy, int16_t& gz) {
    uint8_t buf[14];
    if (!i2cReadBytes(MPU6050_I2C_ADDR, REG_ACCEL_XOUT_H, buf, sizeof(buf))) {
        return false;
    }
    ax = int16_t((uint16_t(buf[0]) << 8) | buf[1]);
    ay = int16_t((uint16_t(buf[2]) << 8) | buf[3]);
    az = int16_t((uint16_t(buf[4]) << 8) | buf[5]);
    gx = int16_t((uint16_t(buf[8]) << 8) | buf[9]);
    gy = int16_t((uint16_t(buf[10]) << 8) | buf[11]);
    gz = int16_t((uint16_t(buf[12]) << 8) | buf[13]);
    return true;
}

bool SensorManager::i2cWriteReg(uint8_t addr, uint8_t reg, uint8_t val) {
    if (i2cMutex_ == nullptr || xSemaphoreTake(i2cMutex_, pdMS_TO_TICKS(10)) != pdTRUE) {
        return false;
    }
    Wire.beginTransmission(addr);
    Wire.write(reg);
    Wire.write(val);
    uint8_t err = Wire.endTransmission(true);
    xSemaphoreGive(i2cMutex_);
    return err == 0;
}

bool SensorManager::i2cReadBytes(uint8_t addr, uint8_t reg, uint8_t* buf, size_t len) {
    if (i2cMutex_ == nullptr || xSemaphoreTake(i2cMutex_, pdMS_TO_TICKS(10)) != pdTRUE) {
        return false;
    }
    Wire.beginTransmission(addr);
    Wire.write(reg);
    uint8_t err = Wire.endTransmission(false);
    bool ok = false;
    if (err == 0) {
        size_t got = Wire.requestFrom(addr, len, true);
        if (got == len) {
            for (size_t i = 0; i < len; ++i) {
                buf[i] = Wire.read();
            }
            ok = true;
        }
    }
    xSemaphoreGive(i2cMutex_);
    return ok;
}

bool SensorManager::probeI2cDevice(uint8_t addr) const {
    if (i2cMutex_ == nullptr || xSemaphoreTake(i2cMutex_, pdMS_TO_TICKS(10)) != pdTRUE) {
        return false;
    }
    Wire.beginTransmission(addr);
    uint8_t err = Wire.endTransmission(true);
    xSemaphoreGive(i2cMutex_);
    return err == 0;
}
