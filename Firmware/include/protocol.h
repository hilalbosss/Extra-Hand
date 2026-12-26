#pragma once

#include <Arduino.h>
#include <stdint.h>
#include "config_pins.h"

// ============================================================================
// Dual-Mode Serial Protocol (ASCII Interactive <-> 50 Hz Binary Frames)
// Matches PRD FR-3 byte-for-byte (500000 baud single-rate, little-endian, CRC-8)
// ============================================================================

enum class ProtoMode : uint8_t {
    ASCII = 0,
    BINARY = 1,
};

enum RxCmdMode : uint8_t {
    CMD_ESTOP = 0,
    CMD_HOLD_HOME = 1,
    CMD_TRACK_RAD = 2,
    CMD_EXIT_ASCII = 4,
};

enum TxMsgType : uint8_t {
    MSG_STATE_50HZ = 1,
    MSG_ACK_STATUS = 2,
};

static constexpr uint8_t TX_HEADER_0 = 0xAA;
static constexpr uint8_t TX_HEADER_1 = 0x55;
static constexpr uint8_t RX_HEADER_0 = 0x55;
static constexpr uint8_t RX_HEADER_1 = 0xAA;

#pragma pack(push, 1)
struct TxStatePacket {
    uint8_t header[2];    // [0..1]   0xAA, 0x55
    uint8_t msgType;      // [2]      1=state 50Hz, 2=ack/status
    uint8_t statusFlags;  // [3]      STATUS_* bitmask
    uint32_t seq;         // [4..7]
    uint32_t tUs;         // [8..11]
    float gravity[3];     // [12..23]
    float gyroRads[3];    // [24..35]
    float accG[3];        // [36..47]
    float jposRad[8];     // [48..79]
    uint8_t crc8;         // [80]     CRC-8 poly 0x07 over bytes [2..79]
};

struct RxCmdPacket {
    uint8_t header[2];    // [0..1]   0x55, 0xAA
    uint8_t cmdMode;      // [2]      RxCmdMode
    uint8_t flags;        // [3]      reserved / control flags
    uint32_t seq;         // [4..7]
    float targetRad[8];   // [8..39]
    uint8_t crc8;         // [40]     CRC-8 poly 0x07 over bytes [2..39]
};
#pragma pack(pop)

static_assert(sizeof(TxStatePacket) == 81, "TxStatePacket size mismatch with PRD (81 bytes)");
static_assert(sizeof(RxCmdPacket) == 41, "RxCmdPacket size mismatch with PRD (41 bytes)");

using AsciiLineCallback = void (*)(const char* line);
using BinaryPacketCallback = void (*)(const RxCmdPacket& cmd);
using ModeChangeCallback = void (*)(ProtoMode newMode);

uint8_t crc8Compute(const uint8_t* data, size_t len);

class SerialProtocol {
public:
    void begin(Stream& port, AsciiLineCallback asciiCb, BinaryPacketCallback binCb,
               ModeChangeCallback modeCb = nullptr);

    void poll();
    void sendTxPacket(TxStatePacket& pkt);
    void setMode(ProtoMode mode);

    ProtoMode getMode() const { return mode_; }
    uint32_t getValidRxCount() const { return validRxCount_; }
    uint32_t getBadCrcCount() const { return badCrcCount_; }

private:
    static constexpr size_t ASCII_BUF_SIZE = 128;

    Stream* port_ = nullptr;
    ProtoMode mode_ = ProtoMode::ASCII;

    AsciiLineCallback asciiCb_ = nullptr;
    BinaryPacketCallback binCb_ = nullptr;
    ModeChangeCallback modeCb_ = nullptr;

    char asciiBuf_[ASCII_BUF_SIZE] = {0};
    size_t asciiLen_ = 0;
    uint8_t escState_ = 0;  // 0=normal, 1=got ESC(0x1B), 2=inside CSI ESC[...

    uint8_t binBuf_[sizeof(RxCmdPacket)] = {0};
    size_t binLen_ = 0;
    uint32_t lastBinByteMs_ = 0;

    uint32_t validRxCount_ = 0;
    uint32_t badCrcCount_ = 0;

    void handleAsciiByte(uint8_t b);
    void handleBinaryByte(uint8_t b);
    void shiftBinToNextHeader();
};
