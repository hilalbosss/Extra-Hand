#include "calibration.h"

#include <Preferences.h>
#include <math.h>
#include <string.h>

namespace {
constexpr const char* NVS_NAMESPACE = "ah_cal";
constexpr const char* NVS_KEY_BLOB = "cal_blob_v1";
constexpr uint32_t CAL_BLOB_MAGIC = 0x41484331UL;  // "AHC1"

struct NvsCalBlob {
    uint32_t magic;
    uint8_t count;
    ServoCal servos[NUM_SERVOS];
};
}  // namespace

constexpr float CalibrationManager::CAL_TARGETS_RAD[ServoCal::NUM_CAL_POINTS];

void CalibrationManager::begin() {
    resetDefaults();

    Preferences prefs;
    if (!prefs.begin(NVS_NAMESPACE, true)) {
        return;
    }
    NvsCalBlob blob{};
    size_t readLen = prefs.getBytes(NVS_KEY_BLOB, &blob, sizeof(blob));
    prefs.end();

    if (readLen == sizeof(blob) && blob.magic == CAL_BLOB_MAGIC && blob.count == NUM_SERVOS) {
        memcpy(servos_, blob.servos, sizeof(servos_));
        for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
            servos_[i].cmdSign = (servos_[i].cmdSign >= 0) ? 1 : -1;
            if (servos_[i].usPerRad < 100.0f || !isfinite(servos_[i].usPerRad)) {
                servos_[i].usPerRad = DEFAULT_US_PER_RAD;
            }
            if (servos_[i].pulseMinUs < ABS_PULSE_MIN_US) servos_[i].pulseMinUs = ABS_PULSE_MIN_US;
            if (servos_[i].pulseMaxUs > ABS_PULSE_MAX_US) servos_[i].pulseMaxUs = ABS_PULSE_MAX_US;
        }
    }
}

bool CalibrationManager::save() {
    Preferences prefs;
    if (!prefs.begin(NVS_NAMESPACE, false)) {
        return false;
    }
    NvsCalBlob blob{};
    blob.magic = CAL_BLOB_MAGIC;
    blob.count = NUM_SERVOS;
    memcpy(blob.servos, servos_, sizeof(servos_));
    size_t written = prefs.putBytes(NVS_KEY_BLOB, &blob, sizeof(blob));
    prefs.end();
    return written == sizeof(blob);
}

void CalibrationManager::resetDefaults() {
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        initDefaultServo(i);
    }
}

void CalibrationManager::initDefaultServo(uint8_t idx) {
    ServoCal& s = servos_[idx];
    s.pulseMinUs = ABS_PULSE_MIN_US;
    s.pulseMaxUs = ABS_PULSE_MAX_US;
    s.pulseZeroUs = DEFAULT_PULSE_ZERO_US;
    s.usPerRad = DEFAULT_US_PER_RAD;
    s.cmdSign = DEFAULT_CMD_SIGN;
    // Reasonable uncalibrated baseline based on measured MG90S wiper sweep (~100..2980 mV)
    const float defaultMv[ServoCal::NUM_CAL_POINTS] = {200.0f, 950.0f, 1700.0f, 2340.0f, 2980.0f};
    for (uint8_t k = 0; k < ServoCal::NUM_CAL_POINTS; ++k) {
        s.calRad[k] = CAL_TARGETS_RAD[k];
        s.adcMv[k] = defaultMv[k];
    }
    s.valid = false;
}

bool CalibrationManager::isAllCalibrated() const {
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        if (!servos_[i].valid) return false;
    }
    return true;
}

const ServoCal& CalibrationManager::get(uint8_t idx) const {
    return servos_[idx < NUM_SERVOS ? idx : 0];
}

uint16_t CalibrationManager::radToPulseUs(uint8_t idx, float rad) const {
    const ServoCal& s = get(idx);
    if (!isfinite(rad)) {
        return s.pulseZeroUs;
    }
    float clampedRad = rad;
    if (clampedRad < JOINT_MIN_RAD) clampedRad = JOINT_MIN_RAD;
    if (clampedRad > JOINT_MAX_RAD) clampedRad = JOINT_MAX_RAD;

    float pulseF = float(s.pulseZeroUs) + float(s.cmdSign) * clampedRad * s.usPerRad;
    long pulse = lroundf(pulseF);
    if (pulse < long(s.pulseMinUs)) pulse = s.pulseMinUs;
    if (pulse > long(s.pulseMaxUs)) pulse = s.pulseMaxUs;
    return uint16_t(pulse);
}

float CalibrationManager::pulseUsToRad(uint8_t idx, uint16_t pulseUs) const {
    const ServoCal& s = get(idx);
    return float(s.cmdSign) * (float(pulseUs) - float(s.pulseZeroUs)) / s.usPerRad;
}

float CalibrationManager::mvToRad(uint8_t idx, float mv) const {
    const ServoCal& s = get(idx);
    if (!isfinite(mv)) return 0.0f;

    // Piecewise linear interpolation along monotonic ascending (adcMv -> calRad)
    uint8_t seg = 0;
    if (mv <= s.adcMv[0]) {
        seg = 0;
    } else if (mv >= s.adcMv[ServoCal::NUM_CAL_POINTS - 1]) {
        seg = ServoCal::NUM_CAL_POINTS - 2;
    } else {
        for (uint8_t k = 0; k < ServoCal::NUM_CAL_POINTS - 1; ++k) {
            if (mv <= s.adcMv[k + 1]) {
                seg = k;
                break;
            }
        }
    }

    float dv = s.adcMv[seg + 1] - s.adcMv[seg];
    if (dv < 5.0f) {
        // Fallback to overall span if adjacent segment is flat
        float totalDv = s.adcMv[ServoCal::NUM_CAL_POINTS - 1] - s.adcMv[0];
        if (totalDv < 50.0f) return 0.0f;
        float rad = s.calRad[0] +
                    (mv - s.adcMv[0]) * (s.calRad[ServoCal::NUM_CAL_POINTS - 1] - s.calRad[0]) /
                        totalDv;
        if (rad < -1.75f) rad = -1.75f;
        if (rad > 1.75f) rad = 1.75f;
        return rad;
    }

    float t = (mv - s.adcMv[seg]) / dv;
    float rad = s.calRad[seg] + t * (s.calRad[seg + 1] - s.calRad[seg]);
    if (rad < -1.75f) rad = -1.75f;
    if (rad > 1.75f) rad = 1.75f;
    return rad;
}

bool CalibrationManager::setCalPoints(uint8_t idx, const float calRad[ServoCal::NUM_CAL_POINTS],
                                      const float mvPoints[ServoCal::NUM_CAL_POINTS]) {
    if (idx >= NUM_SERVOS) return false;
    // Validate strictly increasing ADC mV with CW +rad and minimum electrical span
    for (uint8_t k = 0; k < ServoCal::NUM_CAL_POINTS; ++k) {
        if (!isfinite(mvPoints[k]) || !isfinite(calRad[k])) return false;
        if (k > 0 && mvPoints[k] <= mvPoints[k - 1] + 20.0f) return false;
    }
    if (mvPoints[ServoCal::NUM_CAL_POINTS - 1] - mvPoints[0] < 500.0f) {
        return false;
    }

    ServoCal& s = servos_[idx];
    for (uint8_t k = 0; k < ServoCal::NUM_CAL_POINTS; ++k) {
        s.calRad[k] = calRad[k];
        s.adcMv[k] = mvPoints[k];
    }
    s.valid = true;
    return true;
}

bool CalibrationManager::setZeroOffsetUs(uint8_t idx, int16_t offsetFrom1500Us) {
    if (idx >= NUM_SERVOS) return false;
    if (offsetFrom1500Us < -300 || offsetFrom1500Us > 300) return false;

    ServoCal& s = servos_[idx];
    uint16_t newZero = uint16_t(long(DEFAULT_PULSE_ZERO_US) + long(offsetFrom1500Us));
    if (newZero < s.pulseMinUs + 100 || newZero > s.pulseMaxUs - 100) return false;

    // Preserve physical mV->angle mapping when electrical zero shifts
    float deltaZeroRad = float(s.cmdSign) * (float(newZero) - float(s.pulseZeroUs)) / s.usPerRad;
    for (uint8_t k = 0; k < ServoCal::NUM_CAL_POINTS; ++k) {
        s.calRad[k] -= deltaZeroRad;
    }
    s.pulseZeroUs = newZero;
    return true;
}

bool CalibrationManager::setLimitsUs(uint8_t idx, uint16_t minUs, uint16_t maxUs) {
    if (idx >= NUM_SERVOS) return false;
    if (minUs < ABS_PULSE_MIN_US || maxUs > ABS_PULSE_MAX_US || minUs + 200 > maxUs) {
        return false;
    }
    ServoCal& s = servos_[idx];
    s.pulseMinUs = minUs;
    s.pulseMaxUs = maxUs;
    if (s.pulseZeroUs < minUs + 50) s.pulseZeroUs = minUs + 50;
    if (s.pulseZeroUs > maxUs - 50) s.pulseZeroUs = maxUs - 50;
    return true;
}

void CalibrationManager::printSummary(Stream& out) const {
    out.println(F("=== Servo Calibration Table (5-pt NVS) ==="));
    out.println(F("idx | name           | cal | zero_us | [min, max] | mV [-90,-45,0,+45,+90]deg | slope(rad/V)"));
    for (uint8_t i = 0; i < NUM_SERVOS; ++i) {
        const ServoCal& s = servos_[i];
        float spanMv = s.adcMv[4] - s.adcMv[0];
        float spanRad = s.calRad[4] - s.calRad[0];
        float radPerVolt = (spanMv > 1.0f) ? (spanRad * 1000.0f / spanMv) : 0.0f;
        out.printf("%2u  | %-14s |  %s  |  %4u   | [%4u,%4u] | %4.0f,%4.0f,%4.0f,%4.0f,%4.0f | %+.3f\n",
                   i, SERVO_NAMES[i], s.valid ? "Y" : "N", s.pulseZeroUs, s.pulseMinUs,
                   s.pulseMaxUs, s.adcMv[0], s.adcMv[1], s.adcMv[2], s.adcMv[3], s.adcMv[4],
                   radPerVolt);
    }
}
