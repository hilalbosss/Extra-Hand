#include "protocol.h"

#include <ctype.h>
#include <string.h>

uint8_t crc8Compute(const uint8_t* data, size_t len) {
    uint8_t crc = 0x00;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8; ++b) {
            if (crc & 0x80U) {
                crc = uint8_t((crc << 1) ^ 0x07U);
            } else {
                crc = uint8_t(crc << 1);
            }
        }
    }
    return crc;
}

void SerialProtocol::begin(Stream& port, AsciiLineCallback asciiCb, BinaryPacketCallback binCb,
                           ModeChangeCallback modeCb) {
    port_ = &port;
    asciiCb_ = asciiCb;
    binCb_ = binCb;
    modeCb_ = modeCb;
    mode_ = ProtoMode::ASCII;
    asciiLen_ = 0;
    binLen_ = 0;
    validRxCount_ = 0;
    badCrcCount_ = 0;
}

void SerialProtocol::setMode(ProtoMode mode) {
    if (mode_ == mode) return;
    mode_ = mode;
    asciiLen_ = 0;
    escState_ = 0;
    binLen_ = 0;
    if (modeCb_ != nullptr) {
        modeCb_(mode_);
    }
}

void SerialProtocol::sendTxPacket(TxStatePacket& pkt) {
    if (port_ == nullptr) return;
    pkt.header[0] = TX_HEADER_0;
    pkt.header[1] = TX_HEADER_1;
    // CRC-8 covers bytes [2..79] (78 bytes)
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(&pkt);
    pkt.crc8 = crc8Compute(raw + 2, sizeof(TxStatePacket) - 3);
    port_->write(raw, sizeof(TxStatePacket));
}

void SerialProtocol::poll() {
    if (port_ == nullptr) return;

    // Reset partial binary frame on stall so corrupt bytes don't block next packet
    if (binLen_ > 0 && uint32_t(millis() - lastBinByteMs_) > 50UL) {
        if (mode_ == ProtoMode::ASCII && binLen_ == 1 && binBuf_[0] == RX_HEADER_0) {
            // Single 'U' (0x55) typed by user with no second byte yet: keep waiting cleanly
        } else {
            binLen_ = 0;
        }
    }

    while (port_->available() > 0) {
        int ch = port_->read();
        if (ch < 0) break;
        uint8_t b = uint8_t(ch);

        if (mode_ == ProtoMode::BINARY) {
            handleBinaryByte(b);
        } else {
            handleAsciiByte(b);
        }
    }
}

void SerialProtocol::handleAsciiByte(uint8_t b) {
    // Allow seamless auto-switch if laptop transmits a binary 0x55 0xAA frame immediately
    if (binLen_ > 0) {
        if (binLen_ == 1 && b != RX_HEADER_1) {
            // Was ASCII starting with 'U' (0x55), flush both into ASCII parser
            uint8_t first = binBuf_[0];
            binLen_ = 0;
            if (asciiLen_ + 1 < ASCII_BUF_SIZE) {
                asciiBuf_[asciiLen_++] = char(first);
            }
            // Fall through to handle current byte `b` as ASCII
        } else {
            binBuf_[binLen_++] = b;
            lastBinByteMs_ = millis();
            if (binLen_ == sizeof(RxCmdPacket)) {
                RxCmdPacket pkt;
                memcpy(&pkt, binBuf_, sizeof(pkt));
                uint8_t expected = crc8Compute(binBuf_ + 2, sizeof(RxCmdPacket) - 3);
                binLen_ = 0;
                if (pkt.crc8 == expected) {
                    validRxCount_++;
                    if (pkt.cmdMode != CMD_EXIT_ASCII) {
                        setMode(ProtoMode::BINARY);
                    }
                    if (binCb_ != nullptr) {
                        binCb_(pkt);
                    }
                } else {
                    badCrcCount_++;
                }
            }
            return;
        }
    } else if (asciiLen_ == 0 && b == RX_HEADER_0) {
        binBuf_[0] = b;
        binLen_ = 1;
        lastBinByteMs_ = millis();
        return;
    }

    if (b == 0x1B) {
        escState_ = 1;
        return;
    }
    if (escState_ == 1) {
        escState_ = (b == '[') ? 2 : 0;
        return;
    }
    if (escState_ == 2) {
        if (b >= 0x40 && b <= 0x7E) escState_ = 0;
        return;
    }

    if (b == '\r' || b == '\n') {
        if (asciiLen_ > 0) {
            asciiBuf_[asciiLen_] = '\0';
            // Trim trailing spaces
            while (asciiLen_ > 0 && isspace(static_cast<unsigned char>(asciiBuf_[asciiLen_ - 1]))) {
                asciiBuf_[--asciiLen_] = '\0';
            }
            // Case-insensitive fast check for "BIN" auto-switch
            if (strcasecmp(asciiBuf_, "BIN") == 0) {
                asciiLen_ = 0;
                setMode(ProtoMode::BINARY);
                return;
            }
            if (asciiLen_ > 0 && asciiCb_ != nullptr) {
                asciiCb_(asciiBuf_);
            }
            asciiLen_ = 0;
        }
        return;
    }

    if (b == '\b' || b == 0x7F) {
        if (asciiLen_ > 0) asciiLen_--;
        return;
    }

    if (asciiLen_ + 1 < ASCII_BUF_SIZE && b >= 0x20 && b < 0x7F) {
        asciiBuf_[asciiLen_++] = char(b);
    }
}

void SerialProtocol::shiftBinToNextHeader() {
    for (size_t i = 1; i < binLen_; ++i) {
        if (binBuf_[i] == RX_HEADER_0) {
            size_t rem = binLen_ - i;
            memmove(binBuf_, binBuf_ + i, rem);
            binLen_ = rem;
            return;
        }
    }
    binLen_ = 0;
}

void SerialProtocol::handleBinaryByte(uint8_t b) {
    lastBinByteMs_ = millis();

    if (binLen_ == 0) {
        if (b == RX_HEADER_0) {
            binBuf_[binLen_++] = b;
        }
        return;
    }

    if (binLen_ == 1) {
        if (b == RX_HEADER_1) {
            binBuf_[binLen_++] = b;
        } else if (b == RX_HEADER_0) {
            binBuf_[0] = RX_HEADER_0;
            binLen_ = 1;
        } else {
            binLen_ = 0;
        }
        return;
    }

    binBuf_[binLen_++] = b;
    if (binLen_ == sizeof(RxCmdPacket)) {
        RxCmdPacket pkt;
        memcpy(&pkt, binBuf_, sizeof(pkt));
        uint8_t expected = crc8Compute(binBuf_ + 2, sizeof(RxCmdPacket) - 3);
        if (pkt.crc8 == expected) {
            binLen_ = 0;
            validRxCount_++;
            if (pkt.cmdMode == CMD_EXIT_ASCII) {
                if (binCb_ != nullptr) binCb_(pkt);
                setMode(ProtoMode::ASCII);
                return;
            }
            if (binCb_ != nullptr) {
                binCb_(pkt);
            }
        } else {
            badCrcCount_++;
            shiftBinToNextHeader();
        }
    }
}
