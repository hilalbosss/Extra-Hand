import argparse
import math
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
FIRMWARE_SCRIPTS = ROOT_DIR / "Firmware" / "scripts"
if str(FIRMWARE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FIRMWARE_SCRIPTS))

from protocol_client import CMD_TRACK_RAD, Esp32SerialClient, TxState  # noqa: E402

CONTROL_DT = 0.02
JOINT_MIN_RAD = -1.57079632679
JOINT_MAX_RAD = 1.57079632679
MAX_STEP_RAD_20MS = 0.15
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

CURL_SIGN = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
FINGER_CONFIG = [
    (5, 6, 8, 170.0, 60.0),
    (9, 10, 12, 170.0, 60.0),
    (13, 14, 16, 170.0, 60.0),
    (2, 3, 4, 168.0, 115.0),
]


def finger_curl_ratio(
    world_lms, a: int, b: int, c: int, straight_deg: float, bent_deg: float
) -> float:
    pa = np.array([world_lms[a].x, world_lms[a].y, world_lms[a].z], dtype=np.float32)
    pb = np.array([world_lms[b].x, world_lms[b].y, world_lms[b].z], dtype=np.float32)
    pc = np.array([world_lms[c].x, world_lms[c].y, world_lms[c].z], dtype=np.float32)
    v1 = pa - pb
    v2 = pc - pb
    cos_ang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    angle_deg = float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
    return float(np.clip((straight_deg - angle_deg) / (straight_deg - bent_deg), 0.0, 1.0))


def landmarks_to_8_servos(world_lms, open_rad: float = 0.0, max_curl_rad: float = 1.57) -> tuple[np.ndarray, np.ndarray]:
    curls = np.array(
        [
            finger_curl_ratio(world_lms, a, b, c, s_deg, b_deg)
            for (a, b, c, s_deg, b_deg) in FINGER_CONFIG
        ],
        dtype=np.float32,
    )
    curl_rad = CURL_SIGN * (open_rad + curls * (max_curl_rad - open_rad))
    target_rad = np.stack([curl_rad, -curl_rad], axis=1).reshape(8)
    return np.clip(target_rad, JOINT_MIN_RAD, JOINT_MAX_RAD).astype(np.float32), curls


class HandBridge50Hz:
    def __init__(self, client: Esp32SerialClient, start_pose: np.ndarray) -> None:
        self.client = client
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._desired = np.clip(start_pose.astype(np.float32), JOINT_MIN_RAD, JOINT_MAX_RAD)
        self._sent = self._desired.copy()
        self._latest: Optional[TxState] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def set_target(self, target_rad: np.ndarray) -> None:
        clamped = np.clip(np.asarray(target_rad, dtype=np.float32), JOINT_MIN_RAD, JOINT_MAX_RAD)
        with self._lock:
            self._desired = clamped

    def latest_state(self) -> Optional[TxState]:
        with self._lock:
            return self._latest

    def _run(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                desired = self._desired.copy()
            delta = np.clip(desired - self._sent, -MAX_STEP_RAD_20MS, MAX_STEP_RAD_20MS)
            self._sent = np.clip(self._sent + delta, JOINT_MIN_RAD, JOINT_MAX_RAD)
            try:
                self.client.send_cmd(CMD_TRACK_RAD, self._sent)
                st = self.client.read_state(timeout_s=0.015, drain_latest=True)
                if st is not None:
                    with self._lock:
                        self._latest = st
            except Exception:
                pass
            next_t += CONTROL_DT
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.monotonic()


def ramp_to_pose(client: Esp32SerialClient, target_pose: np.ndarray, duration_s: float) -> None:
    first = client.read_state(timeout_s=0.3, drain_latest=True)
    if first is None:
        raise TimeoutError("Tidak menerima telemetri awal dari ESP32-S3")
    start_pose = np.clip(first.jpos_rad.copy(), JOINT_MIN_RAD, JOINT_MAX_RAD)
    steps = max(1, int(round(duration_s / CONTROL_DT)))
    for s in range(1, steps + 1):
        alpha = 0.5 * (1.0 - math.cos(math.pi * (s / steps)))
        cmd = start_pose + alpha * (target_pose - start_pose)
        client.send_cmd(CMD_TRACK_RAD, cmd)
        client.read_state(timeout_s=0.05, drain_latest=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AmazingHand Webcam Teleop (OpenCV + MediaPipe + ESP32-S3)")
    ap.add_argument("--dry-run", action="store_true", help="Preview kamera saja tanpa koneksi ESP32-S3")
    ap.add_argument("--port", default=None, help="Port serial ESP32-S3 (default: auto-detect)")
    ap.add_argument("--cam", type=int, default=0, help="Index kamera OpenCV (default: 0)")
    ap.add_argument("--open-rad", type=float, default=-1.1, help="Sudut jari terbuka dalam rad (default: 0.0)")
    ap.add_argument("--max-curl", type=float, default=1.35, help="Batas tekuk maksimal dalam rad (default: 1.2)")
    ap.add_argument("--ema", type=float, default=0.25, help="Smoothing EMA 0..1 (default: 0.25)")
    ap.add_argument("--ramp-s", type=float, default=1.5, help="Durasi soft-start awal dalam detik (default: 1.5)")
    ap.add_argument("--allow-uncalibrated", action="store_true", help="Tetap jalan walau NVS CAL=0")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

    stop_flag = [False]

    def on_sigint(_sig, _frame) -> None:
        stop_flag[0] = True

    signal.signal(signal.SIGINT, on_sigint)

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    open_pose = np.stack(
        [CURL_SIGN * args.open_rad, -CURL_SIGN * args.open_rad], axis=1
    ).reshape(8).astype(np.float32)
    smooth_rad = open_pose.copy()
    last_curls = np.zeros(4, dtype=np.float32)

    client: Optional[Esp32SerialClient] = None
    bridge: Optional[HandBridge50Hz] = None
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        detector.close()
        raise RuntimeError(f"Gagal membuka kamera index {args.cam}")

    try:
        if not args.dry_run:
            client = Esp32SerialClient(port=args.port)
            client.open()
            print(f"[SERIAL] Connected to {client.port_name} @ 500000 baud. Switching to binary...")
            ack = client.enter_binary()
            print(f"[ACK] PCA={ack.pca_ok} IMU={ack.imu_ok} CAL={ack.calibrated}")
            if not ack.pca_ok:
                print("[ERROR] PCA9685 tidak terdeteksi.")
                return 1
            if not ack.calibrated and not args.allow_uncalibrated:
                print("[ERROR] Kalibrasi NVS belum aktif. Jalankan 'autocal' dulu atau pakai --allow-uncalibrated.")
                return 1
            print(f"[RAMP] Menuju pose tangan terbuka ({args.open_rad:+.2f} rad) selama {args.ramp_s:.1f}s...")
            ramp_to_pose(client, open_pose, args.ramp_s)
            bridge = HandBridge50Hz(client, open_pose)
            bridge.start()
            print("[LIVE] Teleop aktif (50 Hz). Tombol: ESC/q=Stop, Space=Pause, r=Reset buka.")
        else:
            print("[DRY-RUN] Preview kamera saja. Tombol: ESC/q=Keluar, Space=Pause, r=Reset.")

        paused = False
        t0 = time.monotonic()
        last_ts_ms = -1

        while not stop_flag[0] and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts_ms = max(last_ts_ms + 1, int((time.monotonic() - t0) * 1000))
            last_ts_ms = ts_ms
            result = detector.detect_for_video(mp_img, ts_ms)

            has_hand = bool(result.hand_landmarks and result.hand_world_landmarks)
            if has_hand:
                lms_2d = result.hand_landmarks[0]
                lms_3d = result.hand_world_landmarks[0]

                h, w, _ = frame.shape
                for c in connections:
                    p1 = (int(lms_2d[c.start].x * w), int(lms_2d[c.start].y * h))
                    p2 = (int(lms_2d[c.end].x * w), int(lms_2d[c.end].y * h))
                    cv2.line(frame, p1, p2, (0, 255, 0), 2)
                for lm in lms_2d:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 0, 255), -1)

                if not paused:
                    raw_rad, last_curls = landmarks_to_8_servos(
                        lms_3d, open_rad=args.open_rad, max_curl_rad=args.max_curl
                    )
                    smooth_rad = args.ema * raw_rad + (1.0 - args.ema) * smooth_rad
                    if bridge is not None:
                        bridge.set_target(smooth_rad)

            mode_lbl = "DRY-RUN" if args.dry_run else "LIVE 50Hz"
            state_lbl = "PAUSED" if paused else ("TRACKING" if has_hand else "NO HAND (HOLD)")
            status_line = f"{mode_lbl} | {state_lbl}"
            if bridge is not None and client is not None:
                st = bridge.latest_state()
                if st is not None:
                    status_line += f" | seq={st.seq} crc={client.crc_errors} wdt={st.wdt_trip}"

            curl_line = " | ".join(
                f"F{i + 1}:{int(round(last_curls[i] * 100)):3d}%({smooth_rad[2 * i]:+.2f})"
                for i in range(4)
            )
            cv2.putText(frame, status_line, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(frame, curl_line, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow("AmazingHand Camera Teleop", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("r"):
                smooth_rad = open_pose.copy()
                last_curls = np.zeros(4, dtype=np.float32)
                if bridge is not None:
                    bridge.set_target(smooth_rad)
    finally:
        if bridge is not None:
            bridge.stop()
        if client is not None:
            print("[STOP] Mematikan PCA9685 OE & kembali ke mode ASCII...")
            try:
                client.exit_to_ascii_safely()
            finally:
                client.close()
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
