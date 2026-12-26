#pragma once

#include <stdint.h>

// ============================================================================
// Hardware Pinout & System Configuration — ESP32-S3-WROOM-1 (Firmware)
// ============================================================================

// I2C Bus (400 kHz, shared PCA9685 0x40 + GY-521 MPU6050 0x68/0x72)
static constexpr int PIN_I2C_SDA = 11;
static constexpr int PIN_I2C_SCL = 12;
static constexpr uint32_t I2C_FREQ_HZ = 400000UL;

// PCA9685 Safety Output Enable (Active LOW; boot/watchdog pulls HIGH)
static constexpr int PIN_PCA9685_OE = 14;
static constexpr uint8_t PCA9685_I2C_ADDR = 0x40;
static constexpr uint32_t PCA9685_OSC_HZ = 25000000UL;
static constexpr float SERVO_PWM_FREQ_HZ = 50.0f;

// GY-521 (MPU6050 / clone WHO_AM_I = 0x72)
// Mounted face-up (+Z) on palm, rotated 180 deg around Z vs amazing_hand.xml imu site:
// R_z(180 deg) = diag(-1, -1, +1) -> X and Y inverted, Z kept +1.
static constexpr uint8_t MPU6050_I2C_ADDR = 0x68;
static constexpr float IMU_ACC_SIGN[3] = {-1.0f, -1.0f, 1.0f};
static constexpr float IMU_GYRO_SIGN[3] = {-1.0f, -1.0f, 1.0f};

// 8x Servo MG90S Mapping matching amazing_hand.xml actuator order (0..7):
//   0: finger1_motor1, 1: finger1_motor2, 2: finger2_motor1, 3: finger2_motor2,
//   4: finger3_motor1, 5: finger3_motor2, 6: finger4_motor1, 7: finger4_motor2
static constexpr uint8_t NUM_SERVOS = 8;
static constexpr uint8_t SERVO_PCA_CHANNELS[NUM_SERVOS] = {5, 4, 3, 2, 1, 0, 6, 7};
static constexpr uint8_t SERVO_ADC_PINS[NUM_SERVOS] = {1, 2, 4, 5, 6, 7, 8, 9};

static constexpr const char* SERVO_NAMES[NUM_SERVOS] = {
    "finger1_motor1",
    "finger1_motor2",
    "finger2_motor1",
    "finger2_motor2",
    "finger3_motor1",
    "finger3_motor2",
    "finger4_motor1",
    "finger4_motor2",
};

// Serial & Real-Time Loop Timing
static constexpr uint32_t SERIAL_BAUD = 500000UL;
static constexpr uint32_t IMU_RATE_HZ = 200UL;
static constexpr uint32_t IMU_PERIOD_MS = 1000UL / IMU_RATE_HZ;  // 5 ms
static constexpr uint32_t RL_RATE_HZ = 50UL;
static constexpr uint32_t RL_PERIOD_MS = 1000UL / RL_RATE_HZ;    // 20 ms
static constexpr uint32_t WATCHDOG_TIMEOUT_MS = 100UL;
static constexpr uint32_t SOFT_START_DURATION_MS = 1500UL;

// Servo Pulse & Joint Limits
// MuJoCo +rad = CW rotation = pulse_us decreasing toward 500 us (cmd_sign = -1)
static constexpr uint16_t ABS_PULSE_MIN_US = 500;
static constexpr uint16_t ABS_PULSE_MAX_US = 2500;
static constexpr uint16_t DEFAULT_PULSE_ZERO_US = 1500;
static constexpr float DEFAULT_US_PER_RAD = 1000.0f / 1.57079632679f;  // ~636.62 us/rad
static constexpr int8_t DEFAULT_CMD_SIGN = -1;

static constexpr float JOINT_MIN_RAD = -1.57079632679f;  // -pi/2
static constexpr float JOINT_MAX_RAD = 1.57079632679f;   // +pi/2

// Standing "home" pose from amazing_hand.xml / HandEnv.home_ctrl (rad)
static constexpr float HOME_CTRL[NUM_SERVOS] = {
    0.70f, 0.00f, 0.15f, -0.15f, 0.00f, -0.70f, -0.60f, 0.90f,
};

// Packet Status Flag Bits (TxStatePacket.statusFlags)
static constexpr uint8_t STATUS_PCA_OK = (1U << 0);
static constexpr uint8_t STATUS_IMU_OK = (1U << 1);
static constexpr uint8_t STATUS_CALIBRATED = (1U << 2);
static constexpr uint8_t STATUS_PWM_ON = (1U << 3);
static constexpr uint8_t STATUS_WDT_TRIP = (1U << 4);
static constexpr uint8_t STATUS_OVERRUN = (1U << 5);
