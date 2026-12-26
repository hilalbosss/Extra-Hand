#pragma once

#include <Arduino.h>
#include "config_pins.h"

struct ServoCal {
    static constexpr uint8_t NUM_CAL_POINTS = 5;

    uint16_t pulseMinUs;
    uint16_t pulseMaxUs;
    uint16_t pulseZeroUs;
    float usPerRad;
    int8_t cmdSign;  // -1: MuJoCo +rad (CW) decreases PWM pulse toward 500 us
    float calRad[NUM_CAL_POINTS];
    float adcMv[NUM_CAL_POINTS];
    bool valid;
};

class CalibrationManager {
public:
    static constexpr float CAL_TARGETS_RAD[ServoCal::NUM_CAL_POINTS] = {
        -1.57079632679f,  // -90 deg sim (180 deg servo CCW, ~2500 us)
        -0.78539816339f,  // -45 deg sim (~2000 us)
         0.00000000000f,  //   0 deg sim (90 deg servo center, ~1500 us)
         0.78539816339f,  // +45 deg sim (~1000 us)
         1.57079632679f,  // +90 deg sim (0 deg servo CW, ~500 us)
    };

    void begin();
    bool save();
    void resetDefaults();

    bool isAllCalibrated() const;
    const ServoCal& get(uint8_t idx) const;

    // Angle <-> PWM microseconds
    uint16_t radToPulseUs(uint8_t idx, float rad) const;
    float pulseUsToRad(uint8_t idx, uint16_t pulseUs) const;

    // Feedback mV <-> angle (rad, +CW) via 5-point piecewise linear lookup
    float mvToRad(uint8_t idx, float mv) const;

    // Update parameters / measured calibration points
    bool setCalPoints(uint8_t idx, const float calRad[ServoCal::NUM_CAL_POINTS],
                      const float mvPoints[ServoCal::NUM_CAL_POINTS]);
    bool setZeroOffsetUs(uint8_t idx, int16_t offsetFrom1500Us);
    bool setLimitsUs(uint8_t idx, uint16_t minUs, uint16_t maxUs);

    void printSummary(Stream& out) const;

private:
    ServoCal servos_[NUM_SERVOS];

    void initDefaultServo(uint8_t idx);
};
