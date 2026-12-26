#!/usr/bin/env python3
"""Physical Mechanical Identification & Sim-to-Real Calibration Tool for AmazingHand.

Runs over the 50 Hz binary ESP32-S3 link (no firmware changes needed) with a background
50 Hz thread keeping the 100 ms watchdog alive even during interactive user prompts.

Tests:
  --test step     : Auto step response (0 -> +0.5 -> -0.5 rad) to measure delay (ms),
                    slew speed (rad/s & deg/s), and unloaded tracking error.
  --test deadband : Slow auto/manual degree scan to measure servo <-> fingertip backlash/play.
  --test lift     : Standing at HOME_CTRL on a flat table; measures weight droop and lets you
                    lift each finger (-0.5 / -0.75 / -1.0 rad) to measure tip clearance (mm)
                    with a ruler and check ring-finger stability.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import signal
import sys
import threading
import time
from typing import Optional

import numpy as np

from protocol_client import (
    CMD_TRACK_RAD,
    Esp32SerialClient,
    TxState,
)

JOINT_MIN_RAD = -1.57079632679
JOINT_MAX_RAD = 1.57079632679
HOME_CTRL = np.array([0.70, 0.00, 0.15, -0.15, 0.00, -0.70, -0.60, 0.90], dtype=np.float32)
FINGER_NAMES = ["index (f0)", "middle (f1)", "ring (f2)", "thumb (f3)"]


@dataclass
class Sample50Hz:
    t_host: float
    seq: int
    t_us: int
    cmd_rad: np.ndarray
    jpos_rad: np.ndarray
    gravity: np.ndarray


class LiveController50Hz:
    """Maintains deterministic 50 Hz binary keepalive + telemetry capture on a worker thread."""

    def __init__(self, client: Esp32SerialClient) -> None:
        self.client = client
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._target = np.zeros(8, dtype=np.float32)
        self._latest: Optional[TxState] = None
        self._samples: list[Sample50Hz] = []
        self._recording = False
        self._thread: Optional[threading.Thread] = None
        self.missed_frames = 0

    def start(self, initial_target: np.ndarray) -> TxState:
        ack = self.client.enter_binary()
        with self._lock:
            self._target = np.clip(initial_target, JOINT_MIN_RAD, JOINT_MAX_RAD).astype(np.float32)
            self._latest = ack
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return ack

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def set_target(self, target_rad: np.ndarray) -> None:
        clamped = np.clip(target_rad, JOINT_MIN_RAD, JOINT_MAX_RAD).astype(np.float32)
        with self._lock:
            self._target = clamped

    def get_latest(self) -> Optional[TxState]:
        with self._lock:
            return self._latest

    def start_recording(self) -> None:
        with self._lock:
            self._samples.clear()
            self._recording = True

    def stop_recording(self) -> list[Sample50Hz]:
        with self._lock:
            self._recording = False
            return list(self._samples)

    def ramp_to(self, target_rad: np.ndarray, duration_s: float = 1.2) -> None:
        st = self.get_latest()
        start = np.clip(st.jpos_rad, JOINT_MIN_RAD, JOINT_MAX_RAD) if st is not None else np.zeros(8, dtype=np.float32)
        target = np.clip(target_rad, JOINT_MIN_RAD, JOINT_MAX_RAD).astype(np.float32)
        steps = max(1, int(round(duration_s / 0.02)))
        for s in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * s / steps))
            self.set_target(start + alpha * (target - start))
            time.sleep(0.02)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            st = self.client.read_state(timeout_s=0.04, drain_latest=True)
            with self._lock:
                cmd = self._target.copy()
                if st is not None:
                    self._latest = st
                    if self._recording:
                        self._samples.append(
                            Sample50Hz(
                                t_host=time.monotonic(),
                                seq=st.seq,
                                t_us=st.t_us,
                                cmd_rad=cmd,
                                jpos_rad=st.jpos_rad.copy(),
                                gravity=st.gravity.copy(),
                            )
                        )
                else:
                    self.missed_frames += 1
            self.client.send_cmd(CMD_TRACK_RAD, cmd)


def analyze_step_samples(samples: list[Sample50Hz], ch: int, step_idx: int,
                         from_rad: float, to_rad: float) -> dict[str, float]:
    """Compute transport delay, peak slew velocity, and steady-state error from 50 Hz step."""
    if len(samples) <= step_idx + 10:
        return {"delay_ms": math.nan, "max_vel_rads": 0.0, "max_vel_degs": 0.0,
                "slew_per_step_rad": 0.0, "ss_err_rad": math.nan, "ss_err_deg": math.nan}

    delta = to_rad - from_rad
    sign = 1.0 if delta >= 0 else -1.0
    t0 = samples[step_idx].t_us
    j0 = samples[step_idx].jpos_rad[ch]

    delay_ms = math.nan
    for s in samples[step_idx:]:
        if sign * (s.jpos_rad[ch] - j0) >= 0.025:  # ~1.4 deg threshold above ADC noise
            dt_us = (int(s.t_us) - int(t0)) & 0xFFFFFFFF
            delay_ms = dt_us * 1e-3
            break

    max_vel = 0.0
    win = samples[step_idx:]
    for i in range(1, min(len(win), 40)):
        dt_us = (int(win[i].t_us) - int(win[i - 1].t_us)) & 0xFFFFFFFF
        dt = dt_us * 1e-6
        if 0.005 <= dt <= 0.10:
            vel = sign * (win[i].jpos_rad[ch] - win[i - 1].jpos_rad[ch]) / dt
            if vel > max_vel:
                max_vel = vel

    tail = samples[-10:]
    mean_final = float(np.mean([s.jpos_rad[ch] for s in tail]))
    ss_err = abs(to_rad - mean_final)
    return {
        "delay_ms": delay_ms,
        "max_vel_rads": max_vel,
        "max_vel_degs": math.degrees(max_vel),
        "slew_per_step_rad": max_vel * 0.02,
        "ss_err_rad": ss_err,
        "ss_err_deg": math.degrees(ss_err),
    }


def finger_curl_pose(base_pose: np.ndarray, finger: int, curl_rad: float, side_rad: float = 0.0) -> np.ndarray:
    """Apply curl & side offsets matching RL-AmazingHand/src/finger_lift_video.py & cpg.py."""
    pose = base_pose.copy()
    pose[2 * finger] += curl_rad + side_rad
    pose[2 * finger + 1] += -curl_rad + side_rad
    return np.clip(pose, JOINT_MIN_RAD, JOINT_MAX_RAD)


def run_step_test(ctrl: LiveController50Hz, finger: int) -> None:
    print(f"\n=== TEST 1: STEP RESPONSE (pegang tangan di udara, jari bebas) — {FINGER_NAMES[finger]} ===")
    base = np.zeros(8, dtype=np.float32)
    ctrl.ramp_to(base, duration_s=1.0)
    time.sleep(0.4)

    for offset, label in [(0, "motor1"), (1, "motor2")]:
        ch = 2 * finger + offset
        print(f"\n[STEP] Menguji ch {ch} ({label}) 0.0 -> +0.5 -> -0.5 rad...")
        ctrl.set_target(base)
        time.sleep(0.5)

        ctrl.start_recording()
        time.sleep(0.2)
        t_cmd1 = base.copy()
        t_cmd1[ch] = 0.50
        ctrl.set_target(t_cmd1)
        time.sleep(1.0)

        t_cmd2 = base.copy()
        t_cmd2[ch] = -0.50
        ctrl.set_target(t_cmd2)
        time.sleep(1.2)
        samples = ctrl.stop_recording()
        ctrl.ramp_to(base, duration_s=0.4)

        idx1 = next((i for i, s in enumerate(samples) if s.cmd_rad[ch] > 0.25), 0)
        idx2 = next((i for i, s in enumerate(samples) if s.cmd_rad[ch] < -0.25), len(samples) - 1)
        m_up = analyze_step_samples(samples[:idx2], ch, idx1, 0.0, 0.50)
        m_dn = analyze_step_samples(samples, ch, idx2, 0.50, -0.50)
        other_chs = [i for i in range(8) if i != ch]
        idle_dip_deg = float(np.max(np.ptp([[s.jpos_rad[i] for i in other_chs] for s in samples], axis=0))) * 180.0 / math.pi

        print(f"  0 -> +0.5 rad (28.6 deg) : delay={m_up['delay_ms']:.0f} ms | "
              f"max_vel={m_up['max_vel_rads']:.2f} rad/s ({m_up['max_vel_degs']:.0f} deg/s, "
              f"slew={m_up['slew_per_step_rad']:.3f} rad/20ms) | ss_err={m_up['ss_err_deg']:.1f} deg")
        print(f"  +0.5 -> -0.5 rad (57.3 deg): delay={m_dn['delay_ms']:.0f} ms | "
              f"max_vel={m_dn['max_vel_rads']:.2f} rad/s ({m_dn['max_vel_degs']:.0f} deg/s, "
              f"slew={m_dn['slew_per_step_rad']:.3f} rad/20ms) | ss_err={m_dn['ss_err_deg']:.1f} deg")
        print(f"  idle-channel 5V sag / ADC noise max ptp: {idle_dip_deg:.1f} deg")


def run_deadband_test(ctrl: LiveController50Hz, finger: int, base_mode: str) -> None:
    base = HOME_CTRL.copy() if base_mode == "home" else np.zeros(8, dtype=np.float32)
    print(f"\n=== TEST 2: DEADBAND / BACKLASH SERVO <-> UJUNG JARI — {FINGER_NAMES[finger]} ===")
    print("Pegang tangan di udara. Perhatikan ujung jari & dengarkan celah ball-joint.")
    ctrl.ramp_to(base, duration_s=1.0)

    axis = "curl"
    angle_deg = 0.0
    print("\nPerintah: 'a' = auto scan pelan (0 -> +15 -> -15 -> 0 deg), '+1'/'-1'/'5'/'-5' = geser derajat,")
    print("          'axis curl|side' = ganti sumbu, '0' = reset 0 deg, 'q' = keluar.")
    while True:
        st = ctrl.get_latest()
        m1, m2 = 2 * finger, 2 * finger + 1
        adc1 = math.degrees(st.jpos_rad[m1] - base[m1]) if st else 0.0
        adc2 = math.degrees(st.jpos_rad[m2] - base[m2]) if st else 0.0
        line = input(f"[deadband {FINGER_NAMES[finger]} {axis} cmd={angle_deg:+.1f}deg adc=({adc1:+.1f},{adc2:+.1f})deg]> ").strip().lower()
        if line in ("q", "quit", "exit"):
            break
        elif line == "0":
            angle_deg = 0.0
        elif line.startswith("axis "):
            val = line.split()[1]
            if val in ("curl", "side"):
                axis = val
                angle_deg = 0.0
        elif line == "a":
            print("  [AUTO SCAN] 1 deg tiap 0.55s. Amati DI DERAJAT BERAPA ujung jari mulai bergerak & saat balik arah!")
            seq_deg = list(range(0, 16, 1)) + list(range(14, -16, -1)) + list(range(-14, 1, 1))
            for d in seq_deg:
                rad = math.radians(d)
                pose = finger_curl_pose(base, finger, rad if axis == "curl" else 0.0,
                                        rad if axis == "side" else 0.0)
                ctrl.set_target(pose)
                time.sleep(0.55)
                st_now = ctrl.get_latest()
                a1 = math.degrees(st_now.jpos_rad[m1] - base[m1]) if st_now else 0.0
                a2 = math.degrees(st_now.jpos_rad[m2] - base[m2]) if st_now else 0.0
                print(f"    cmd={d:+3d} deg | adc_offset=({a1:+5.1f}, {a2:+5.1f}) deg")
            angle_deg = 0.0
            continue
        else:
            try:
                angle_deg += float(line)
                angle_deg = max(-60.0, min(60.0, angle_deg))
            except ValueError:
                print("Input tidak dikenal. Pakai angka (mis. +2, -1), 'a', '0', atau 'q'.")
                continue

        rad = math.radians(angle_deg)
        pose = finger_curl_pose(base, finger, rad if axis == "curl" else 0.0,
                                rad if axis == "side" else 0.0)
        ctrl.set_target(pose)
        time.sleep(0.15)


def run_lift_test(ctrl: LiveController50Hz) -> None:
    print("\n=== TEST 3: STANDING DROOP & FINGER LIFT (tangan berdiri di HOME pada meja datar) ===")
    ctrl.ramp_to(HOME_CTRL, duration_s=1.5)
    time.sleep(1.0)
    st = ctrl.get_latest()
    if st is not None:
        droop = st.jpos_rad - HOME_CTRL
        print(f"HOME IMU grav = [{st.gravity[0]:+.3f}, {st.gravity[1]:+.3f}, {st.gravity[2]:+.3f}]")
        print("HOME Static Droop (jpos_adc - HOME_CTRL) akibat beban berat robot:")
        for i in range(8):
            print(f"  ch{i}: cmd={HOME_CTRL[i]:+.2f} adc={st.jpos_rad[i]:+.2f} err={droop[i]:+.3f} rad ({math.degrees(droop[i]):+.1f} deg)")

    print("\nSekarang uji angkat 1 jari ke atas (3 jari lain menumpu berat tangan) & ukur pakai penggaris (mm)!")
    print("Perintah: 'f <0..3>' pilih jari, 'c <rad>' curl (mis. c -0.5, c -0.75, c -1.0), 's <rad>' side, '0' balik HOME, 'q' keluar.")
    finger = 0
    curl = 0.0
    side = 0.0
    while True:
        st = ctrl.get_latest()
        gtxt = f"[{st.gravity[0]:+.2f},{st.gravity[1]:+.2f},{st.gravity[2]:+.2f}]" if st else "n/a"
        cmd = input(f"[lift {FINGER_NAMES[finger]} curl={curl:+.2f} side={side:+.2f} grav={gtxt}]> ").strip().lower()
        if cmd in ("q", "quit", "exit"):
            ctrl.ramp_to(HOME_CTRL, duration_s=0.8)
            break
        elif cmd == "0":
            curl, side = 0.0, 0.0
            ctrl.ramp_to(HOME_CTRL, duration_s=0.8)
        elif cmd.startswith("f "):
            idx = int(cmd.split()[1])
            if 0 <= idx <= 3:
                finger, curl, side = idx, 0.0, 0.0
                ctrl.ramp_to(HOME_CTRL, duration_s=0.8)
        elif cmd.startswith("c "):
            curl = max(-1.5, min(1.5, float(cmd.split()[1])))
            ctrl.ramp_to(finger_curl_pose(HOME_CTRL, finger, curl, side), duration_s=1.0)
            time.sleep(0.3)
            st2 = ctrl.get_latest()
            if st2:
                m1, m2 = 2 * finger, 2 * finger + 1
                err_support = max(abs(st2.jpos_rad[i] - HOME_CTRL[i]) for i in range(8) if i not in (m1, m2))
                print(f"  -> Angkat selesai. max_droop_penumpu={err_support:.3f} rad ({math.degrees(err_support):.1f} deg), "
                      f"grav=[{st2.gravity[0]:+.2f},{st2.gravity[1]:+.2f},{st2.gravity[2]:+.2f}]. Ukur jarak ujung jari ke meja (mm)!")
        elif cmd.startswith("s "):
            side = max(-1.2, min(1.2, float(cmd.split()[1])))
            ctrl.ramp_to(finger_curl_pose(HOME_CTRL, finger, curl, side), duration_s=0.8)
        else:
            print("Contoh: 'f 0' (index), 'c -0.5', 'c -0.75', 'c -1.0', '0' (home), 'q'.")


def main() -> int:
    ap = argparse.ArgumentParser(description="AmazingHand Physical Mechanics Identification")
    ap.add_argument("--test", required=True, choices=["step", "deadband", "lift"])
    ap.add_argument("--finger", type=int, default=0, choices=[0, 1, 2, 3],
                    help="0=Index, 1=Middle, 2=Ring, 3=Thumb")
    ap.add_argument("--base", choices=["zero", "home"], default="zero",
                    help="Starting pose for --test deadband")
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    def on_sigint(_s, _f):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, on_sigint)

    with Esp32SerialClient(port=args.port) as client:
        print(f"[SERIAL] Connected {client.port_name} @ 500000 baud.")
        ctrl = LiveController50Hz(client)
        init_pose = HOME_CTRL if args.test == "lift" else np.zeros(8, dtype=np.float32)
        try:
            ack = ctrl.start(init_pose)
            if not ack.pca_ok or not ack.imu_ok:
                print("[ERROR] PCA9685 or GY-521 not OK!")
                return 1
            if not ack.calibrated:
                print("[WARN] NVS Servo Calibration flag=False! Angles are approximate.")

            if args.test == "step":
                run_step_test(ctrl, args.finger)
            elif args.test == "deadband":
                run_deadband_test(ctrl, args.finger, args.base)
            elif args.test == "lift":
                run_lift_test(ctrl)
        except KeyboardInterrupt:
            print("\n[ABORT] Ctrl+C -> stopping motors cleanly...")
        finally:
            ctrl.stop()
            print("[STOP] PCA9685 OE disabled, ESP32 returned to ASCII mode.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
