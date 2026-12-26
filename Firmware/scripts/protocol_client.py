#!/usr/bin/env python3
"""Serial binary/ASCII client for AmazingHand ESP32-S3 firmware.

Packet layouts match Firmware/include/protocol.h (81 B TX / 41 B RX):
- TX (ESP32 -> Laptop): 81 bytes, header 0xAA 0x55, payload <BBII17f, CRC-8 poly 0x07
- RX (Laptop -> ESP32): 41 bytes, header 0x55 0xAA, payload <BBI8f, CRC-8 poly 0x07
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import time
from typing import Iterable, Optional

import numpy as np

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # Allow pure offline protocol/unit tests without pyserial
    serial = None
    list_ports = None


BAUD_RATE = 500000

TX_HEADER = b"\xaa\x55"
RX_HEADER = b"\x55\xaa"

TX_STRUCT = struct.Struct("<BBII17f")  # msg_type, status_flags, seq, t_us, 17 floats (78 B)
RX_STRUCT = struct.Struct("<BBI8f")     # cmd_mode, flags, seq, 8 floats (38 B)

TX_PACKET_SIZE = 2 + TX_STRUCT.size + 1  # 81 bytes
RX_PACKET_SIZE = 2 + RX_STRUCT.size + 1  # 41 bytes

# RxCmdMode enum (must match protocol.h)
CMD_ESTOP = 0
CMD_HOLD_HOME = 1
CMD_TRACK_RAD = 2
CMD_EXIT_ASCII = 4

# TxMsgType enum
MSG_STATE_50HZ = 1
MSG_ACK_STATUS = 2

# Status flag bitmasks (must match config_pins.h)
STATUS_PCA_OK = 1 << 0
STATUS_IMU_OK = 1 << 1
STATUS_CALIBRATED = 1 << 2
STATUS_PWM_ON = 1 << 3
STATUS_WDT_TRIP = 1 << 4
STATUS_OVERRUN = 1 << 5


def crc8(data: bytes) -> int:
    """Compute CRC-8 (poly=0x07, init=0x00, MSB-first)."""
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


@dataclass
class TxState:
    msg_type: int
    status_flags: int
    seq: int
    t_us: int
    gravity: np.ndarray   # shape (3,), float32
    gyro_rads: np.ndarray  # shape (3,), float32
    acc_g: np.ndarray      # shape (3,), float32
    jpos_rad: np.ndarray   # shape (8,), float32

    @property
    def pca_ok(self) -> bool:
        return bool(self.status_flags & STATUS_PCA_OK)

    @property
    def imu_ok(self) -> bool:
        return bool(self.status_flags & STATUS_IMU_OK)

    @property
    def calibrated(self) -> bool:
        return bool(self.status_flags & STATUS_CALIBRATED)

    @property
    def pwm_on(self) -> bool:
        return bool(self.status_flags & STATUS_PWM_ON)

    @property
    def wdt_trip(self) -> bool:
        return bool(self.status_flags & STATUS_WDT_TRIP)

    @property
    def overrun(self) -> bool:
        return bool(self.status_flags & STATUS_OVERRUN)


def pack_rx_packet(cmd_mode: int, target_rad: Iterable[float],
                   seq: int = 0, flags: int = 0) -> bytes:
    """Serialize a 41-byte Laptop -> ESP32 command frame with CRC-8."""
    targets = [float(x) for x in target_rad]
    if len(targets) != 8:
        raise ValueError(f"Expected 8 target angles, got {len(targets)}")
    if not all(math.isfinite(x) for x in targets):
        raise ValueError(f"Non-finite target_rad rejected: {targets}")

    payload = RX_STRUCT.pack(
        int(cmd_mode) & 0xFF,
        int(flags) & 0xFF,
        int(seq) & 0xFFFFFFFF,
        *targets,
    )
    checksum = crc8(payload)
    return RX_HEADER + payload + bytes((checksum,))


def unpack_tx_packet(frame: bytes) -> Optional[TxState]:
    """Validate and parse an 81-byte ESP32 -> Laptop telemetry frame."""
    if len(frame) != TX_PACKET_SIZE or frame[:2] != TX_HEADER:
        return None
    payload = frame[2:80]
    if crc8(payload) != frame[80]:
        return None

    unpacked = TX_STRUCT.unpack(payload)
    msg_type, status_flags, seq, t_us = unpacked[:4]
    floats = np.asarray(unpacked[4:], dtype=np.float32)
    return TxState(
        msg_type=msg_type,
        status_flags=status_flags,
        seq=seq,
        t_us=t_us,
        gravity=floats[0:3].copy(),
        gyro_rads=floats[3:6].copy(),
        acc_g=floats[6:9].copy(),
        jpos_rad=floats[9:17].copy(),
    )


def find_serial_port(preferred: Optional[str] = None) -> str:
    """Auto-detect ESP32-S3 port, preferring QinHeng UART bridge (1a86:55d3) or ttyACM*."""
    if preferred:
        return preferred
    if list_ports is None:
        raise RuntimeError("pyserial is not installed; install pyserial or use /usr/bin/python3")

    ports = list(list_ports.comports())
    # Priority 1: QinHeng 1a86:55d3 or Espressif 303a:*
    for p in ports:
        if p.vid == 0x1A86 and p.pid == 0x55D3:
            return p.device
    for p in ports:
        if p.vid == 0x303A:
            return p.device
    for p in ports:
        if "ttyACM" in p.device or "ttyUSB" in p.device:
            return p.device
    available = [p.device for p in ports]
    raise RuntimeError(f"No ESP32-S3 serial port found (available: {available})")


class Esp32SerialClient:
    """Manages single-open connection, reset delay, binary switching, and packet I/O."""

    def __init__(self, port: Optional[str] = None, baudrate: int = BAUD_RATE,
                 boot_wait_s: float = 2.5) -> None:
        if serial is None:
            raise RuntimeError("pyserial is required for hardware serial communication")
        self.port_name = find_serial_port(port)
        self.baudrate = baudrate
        self.boot_wait_s = boot_wait_s
        self.ser: Optional[serial.Serial] = None
        self.rx_buf = bytearray()
        self.tx_seq = 0
        self.crc_errors = 0

    def open(self) -> None:
        self.ser = serial.Serial(
            port=self.port_name,
            baudrate=self.baudrate,
            timeout=0.01,
            write_timeout=0.05,
            rtscts=False,
            dsrdtr=False,
        )
        # Opening /dev/ttyACM0 on QinHeng UART bridge resets ESP32-S3 and triggers ~0.8s gyrocal
        if self.boot_wait_s > 0:
            time.sleep(self.boot_wait_s)
        self.ser.reset_input_buffer()
        self.rx_buf.clear()

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None

    def __enter__(self) -> "Esp32SerialClient":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.exit_to_ascii_safely()
        finally:
            self.close()

    def enter_binary(self, timeout_s: float = 2.0) -> TxState:
        if self.ser is None:
            raise RuntimeError("Serial port is not open")
        self.ser.reset_input_buffer()
        self.rx_buf.clear()
        self.ser.write(b"BIN\n")
        self.ser.flush()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            pkt = self.read_state(timeout_s=0.05)
            if pkt is not None:
                return pkt
        raise TimeoutError(f"ESP32-S3 on {self.port_name} did not respond to BIN switch")

    def exit_to_ascii_safely(self) -> None:
        if self.ser is None or not self.ser.is_open:
            return
        zeros = [0.0] * 8
        for _ in range(2):
            self.send_cmd(CMD_ESTOP, zeros)
            time.sleep(0.01)
        self.send_cmd(CMD_EXIT_ASCII, zeros)
        time.sleep(0.03)

    def send_cmd(self, cmd_mode: int, target_rad: Iterable[float], flags: int = 0) -> int:
        if self.ser is None:
            raise RuntimeError("Serial port is not open")
        self.tx_seq += 1
        frame = pack_rx_packet(cmd_mode, target_rad, seq=self.tx_seq, flags=flags)
        self.ser.write(frame)
        return self.tx_seq

    def _consume_next_frame(self) -> Optional[TxState]:
        while len(self.rx_buf) >= TX_PACKET_SIZE:
            idx = self.rx_buf.find(TX_HEADER)
            if idx < 0:
                # Preserve trailing 0xAA byte in case it begins the next header
                if len(self.rx_buf) > 0 and self.rx_buf[-1] == TX_HEADER[0]:
                    self.rx_buf[:] = self.rx_buf[-1:]
                else:
                    self.rx_buf.clear()
                return None
            if idx > 0:
                del self.rx_buf[:idx]
            if len(self.rx_buf) < TX_PACKET_SIZE:
                return None

            candidate = bytes(self.rx_buf[:TX_PACKET_SIZE])
            pkt = unpack_tx_packet(candidate)
            if pkt is not None:
                del self.rx_buf[:TX_PACKET_SIZE]
                return pkt
            # Bad CRC: advance by 1 byte to resync
            self.crc_errors += 1
            del self.rx_buf[:1]
        return None

    def read_state(self, timeout_s: float = 0.04, drain_latest: bool = False) -> Optional[TxState]:
        if self.ser is None:
            raise RuntimeError("Serial port is not open")

        # Drain any bytes already waiting in OS serial buffer
        waiting = self.ser.in_waiting
        if waiting > 0:
            self.rx_buf.extend(self.ser.read(waiting))

        latest = self._consume_next_frame()
        if latest is not None:
            if drain_latest:
                while True:
                    nxt = self._consume_next_frame()
                    if nxt is None:
                        break
                    latest = nxt
            return latest

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            chunk = self.ser.read(max(1, self.ser.in_waiting or 1))
            if chunk:
                self.rx_buf.extend(chunk)
                pkt = self._consume_next_frame()
                if pkt is not None:
                    return pkt
        return None
