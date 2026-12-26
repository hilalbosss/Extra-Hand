#!/usr/bin/env python3
"""Staged Sim-to-Real Deployment Bridge for AmazingHand (ESP32-S3 <-> Laptop)
with MANUAL THUMB OVERRIDE (servo index 6 & index 7 fixed by user angle).

Backup/original unmodified script: scripts/deploy_rl.py

Supports:
  --mode check : Read-only 50 Hz telemetry verification (PWM remains OFF)
  --mode home  : Smooth ramp to HOME_CTRL (fingers 0..5) + manual thumb (6..7)
  --mode cpg   : Staged Stage-1 CPG_TEST gait with manual thumb override
  --mode q     : Tabular Q-learning CPG policy with manual thumb override
  --mode ars   : Closed-loop ARS policy with manual thumb override
  --mode ppo   : Closed-loop PPO policy with manual thumb override
  --mode ol    : Periodic open-loop table with manual thumb override
  --mode sysid : Single-servo chirp excitation with manual thumb override
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import pickle
import signal
import sys
import time
from typing import Optional

import numpy as np

from protocol_client import (
    CMD_ESTOP,
    CMD_TRACK_RAD,
    Esp32SerialClient,
    TxState,
)

# Constants strictly matching RL-AmazingHand/src/hand_env.py and PRD.md
CONTROL_DT = 0.02
ACTION_SCALE = 0.5
TARGET_SPEED = 0.05
JOINT_MIN_RAD = -1.57079632679
JOINT_MAX_RAD = 1.57079632679

# Manual thumb defaults (sim/CW servo degrees: 0..180 deg, 90 deg = 0.0 rad)
DEFAULT_THUMB6_DEG = 65.0   # index 6: finger4_motor1
DEFAULT_THUMB7_DEG = 115.0  # index 7: finger4_motor2

HOME_CTRL = np.array([0.70, 0.00, 0.15, -0.15, 0.00, -0.70, -0.60, 0.90], dtype=np.float32)

# CPG definitions matching RL-AmazingHand/src/cpg.py
TIP_FORWARD = np.array([-1.0, -1.0, -1.0, 1.0], dtype=np.float32)
CPG_PATTERNS = {
    "wave": np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float32),
    "wave_back": np.array([0.75, 0.5, 0.25, 0.0], dtype=np.float32),
    "pairs": np.array([0.0, 0.5, 0.0, 0.5], dtype=np.float32),
    "thumb_vs_fingers": np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32),
    "together": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
}

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
RESULTS_DIR = REPO_ROOT / "RL-AmazingHand" / "results"
PPO_V3_DIR = RESULTS_DIR / "ppo_v3"
DEFAULT_CPG_JSON = RESULTS_DIR / "cpg.json"
DEFAULT_ARS_PARAMS = RESULTS_DIR / "ars_gentle_params.npz"
DEFAULT_Q_JSON = RESULTS_DIR / "q_learning.json"
DEFAULT_Q_TABLE = RESULTS_DIR / "q_table.npy"

Q_ACTION_DELTAS = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
], dtype=np.int32)
Q_ACTION_NAMES = ("keep", "faster", "slower", "longer", "shorter", "bias+", "bias-")

ARS_ALIASES = {
    "gentle": "ars_gentle_params.npz",
    "noclock": "ars_noclock_params.npz",
    "clock": "ars_clock_params.npz",
    "a1": "abl_A1_params.npz",
    "a2": "abl_A2_params.npz",
    "b1": "abl_B1_params.npz",
    "c1": "abl_C1_params.npz",
    "c2": "abl_C2_params.npz",
}

PPO_ALIASES = {
    "v3": "ppo_v3/v3_speed_robust_best_as045_params.pkl",
    "v3_as045": "ppo_v3/v3_speed_robust_best_as045_params.pkl",
    "v3_as050": "ppo_v3/v3_speed_robust_best_as050_params.pkl",
    "v3_as055": "ppo_v3/v3_speed_robust_best_params.pkl",
    "v3_best": "ppo_v3/v3_speed_robust_best_params.pkl",
    "v3_as065": "ppo_v3/v3_speed_robust_best_as065_params.pkl",
    "v3_as075": "ppo_v3/v3_speed_robust_best_as075_params.pkl",
    "v3_s2_as045": "ppo_v3/v3_robust_s2_best_as045_params.pkl",
    "v3_s2_as050": "ppo_v3/v3_robust_s2_best_as050_params.pkl",
    "v3_s2": "ppo_v3/v3_robust_s2_best_params.pkl",
    "v3_s2_as065": "ppo_v3/v3_robust_s2_best_as065_params.pkl",
    "v3_s2_as075": "ppo_v3/v3_robust_s2_best_as075_params.pkl",
    "v3_s0": "ppo_v3/v3_speed_s0_best_params.pkl",
    "ppo_v2": "ppo_v2_params.pkl",
    "ppo_v2_best": "ppo_v2_best_params.pkl",
    "d1": "abl_D1_params.pkl",
    "d1_best": "abl_D1_best_params.pkl",
    "ppo": "ppo_params.pkl",
    "ppo_bigbatch": "ppo_bigbatch_params.pkl",
    "ppo_lownoise": "ppo_lownoise_params.pkl",
}


def servo_deg_to_rad(deg: float) -> float:
    """Convert sim/CW servo angle (0..180 deg, 90=center) to ESP32/sim radians.

    Matches MuJoCo/CW convention (+rad = CW, 90 deg = 0.0 rad):
      0 deg   -> -pi/2 rad (~2500 us)
      65 deg  -> -0.4363 rad (~1778 us)  [same side as HOME_CTRL[6] = -0.60 rad / 55.6 deg]
      90 deg  ->  0.0000 rad (~1500 us)
      115 deg -> +0.4363 rad (~1222 us)  [same side as HOME_CTRL[7] = +0.90 rad / 141.6 deg]
      180 deg -> +pi/2 rad (~500 us)
    """
    return float(np.clip(math.radians(deg - 90.0), JOINT_MIN_RAD, JOINT_MAX_RAD))


def rad_to_servo_deg(rad: float) -> float:
    """Inverse of servo_deg_to_rad: ESP32/sim radians -> servo angle (deg)."""
    return 90.0 + math.degrees(float(rad))


def apply_manual_thumb(target_rad: np.ndarray, thumb6_rad: float, thumb7_rad: float) -> np.ndarray:
    """Return a copy of target_rad with thumb indices 6 & 7 fixed to manual angles."""
    out = np.array(target_rad, dtype=np.float32, copy=True)
    out[6] = float(np.clip(thumb6_rad, JOINT_MIN_RAD, JOINT_MAX_RAD))
    out[7] = float(np.clip(thumb7_rad, JOINT_MIN_RAD, JOINT_MAX_RAD))
    return out


def resolve_params_path(spec: str, mode: str = "ars") -> Path:
    key = spec.strip().lower()
    if mode == "ppo":
        aliases = PPO_ALIASES
    elif mode == "ars":
        aliases = ARS_ALIASES
    else:
        aliases = {}
    if key in aliases:
        return RESULTS_DIR / aliases[key]
    p = Path(spec)
    if p.exists():
        return p
    if mode == "ol":
        suffixes = ("_ol_table.npy", ".npy")
        search_dirs = (PPO_V3_DIR, RESULTS_DIR)
    elif mode == "ppo":
        suffixes = ("_params.pkl", ".pkl")
        search_dirs = (PPO_V3_DIR, RESULTS_DIR)
    else:
        suffixes = ("_params.npz", ".npz")
        search_dirs = (RESULTS_DIR,)
    for base in search_dirs:
        for suffix in suffixes:
            candidate = base / f"{spec}{suffix}"
            if candidate.exists():
                return candidate
    return p


def _load_policy_metadata(params_path: Path, obs_dim: int, clock_hz: Optional[float],
                          action_scale: Optional[float]) -> tuple[Optional[float], float]:
    """Resolve clock_hz and action_scale from sibling training .json when omitted."""
    candidates: list[Path] = []
    for suffix in ("_ol_table.npy", "_params.pkl", "_params.npz", "_best_params.pkl"):
        if params_path.name.endswith(suffix):
            repl = "_ol.json" if suffix == "_ol_table.npy" else ".json"
            candidates.append(params_path.with_name(params_path.name[: -len(suffix)] + repl))
    candidates.append(params_path.with_suffix(".json"))

    settings: dict = {}
    for meta_path in candidates:
        if meta_path != params_path and meta_path.exists():
            settings = json.loads(meta_path.read_text()).get("settings", {})
            break
    if clock_hz is None and obs_dim == 36:
        clock_hz = settings.get("clock")
    if action_scale is None:
        action_scale = settings.get("action_scale", ACTION_SCALE)
    return (float(clock_hz) if clock_hz is not None else None), float(action_scale)


def cpg_stroke_shape(u: np.ndarray, duty: float) -> np.ndarray:
    stance = 1.0 - 2.0 * u / duty
    swing = -1.0 + 2.0 * (u - duty) / (1.0 - duty)
    return np.where(u < duty, stance, swing)


def cpg_policy_at(gait: dict, cycles: float, amp_scale: float = 1.0) -> np.ndarray:
    """Pure NumPy exact equivalent of RL-AmazingHand/src/cpg.py:policy_at."""
    phase = CPG_PATTERNS[gait["pattern"]]
    duty = float(gait["duty"])
    stroke = float(gait["stroke"]) * amp_scale
    side_amp = float(gait["side"][0]) * amp_scale
    side_lag = float(gait["side"][1])
    bias = float(gait["bias"]) * amp_scale

    u = np.mod(cycles + phase, 1.0)
    curl = TIP_FORWARD * (stroke * cpg_stroke_shape(u, duty) + bias)
    side = side_amp * np.sin(2.0 * math.pi * (u + side_lag))
    motors = np.stack([curl + side, -curl + side], axis=1).reshape(-1)
    return np.clip(motors / ACTION_SCALE, -1.0, 1.0).astype(np.float32)


class QLearningPolicy:
    """Tabular Q-learning CPG-steering policy matching RL-AmazingHand/src/q_learning.py."""

    def __init__(self, json_path: Path = DEFAULT_Q_JSON,
                 table_path: Path = DEFAULT_Q_TABLE) -> None:
        meta = json.loads(json_path.read_text())
        self.base_gait = dict(meta["base_gait"])
        self.freqs = [float(x) for x in meta["levels"]["freq"]]
        self.strokes = [float(x) for x in meta["levels"]["stroke"]]
        self.biases = [float(x) for x in meta["levels"]["bias"]]
        self.bins = np.asarray(meta["bins"], dtype=np.float32)  # shape (3, 2)
        self.decision_steps = int(meta["settings"]["decision_steps"])
        self.q_table = np.asarray(np.load(table_path), dtype=np.float32)

        self.radices = (3, 3, 3, len(self.freqs), len(self.strokes), len(self.biases))
        expected_states = int(np.prod(self.radices))
        if self.q_table.shape != (expected_states, len(Q_ACTION_DELTAS)):
            raise ValueError(
                f"Expected Q-table shape {(expected_states, len(Q_ACTION_DELTAS))}, got {self.q_table.shape}"
            )

        freq_idx = int(np.argmin(np.abs(np.asarray(self.freqs) - float(self.base_gait["freq"]))))
        self.gait_idx = np.array([freq_idx, len(self.strokes) // 2, len(self.biases) // 2], dtype=np.int32)
        self.max_levels = np.array([len(self.freqs) - 1, len(self.strokes) - 1, len(self.biases) - 1], dtype=np.int32)
        self.cycles = 0.0
        self.step_count = 0
        self.last_decision_name = "keep"

    def discretize(self, state: TxState) -> int:
        gyro_norm = float(np.linalg.norm(state.gyro_rads))
        feats = (float(state.gravity[0]), float(state.gravity[1]), gyro_norm)
        dims = [int(np.digitize(feats[i], self.bins[i])) for i in range(3)] + self.gait_idx.tolist()
        idx = 0
        for d, radix in zip(dims, self.radices):
            idx = idx * radix + d
        return idx

    def current_gait(self) -> dict:
        g = dict(self.base_gait)
        g["freq"] = self.freqs[int(self.gait_idx[0])]
        g["stroke"] = self.strokes[int(self.gait_idx[1])]
        g["bias"] = self.biases[int(self.gait_idx[2])]
        return g

    def step(self, state: TxState, amp_scale: float = 1.0) -> np.ndarray:
        if self.step_count % self.decision_steps == 0:
            s_idx = self.discretize(state)
            act_id = int(np.argmax(self.q_table[s_idx]))
            self.last_decision_name = Q_ACTION_NAMES[act_id]
            self.gait_idx = np.clip(self.gait_idx + Q_ACTION_DELTAS[act_id], 0, self.max_levels)

        gait = self.current_gait()
        fade = min(1.0, (self.step_count * CONTROL_DT) / 1.0)
        action = cpg_policy_at(gait, self.cycles, amp_scale=amp_scale * fade)
        self.cycles = (self.cycles + float(gait["freq"]) * CONTROL_DT) % 1.0
        self.step_count += 1
        return action


class ArsPolicy:
    """Loaded ARS linear policy + observation normalizer with safe_std guard."""

    def __init__(self, params_path: Path, clock_hz: Optional[float] = None,
                 action_scale: Optional[float] = None) -> None:
        data = np.load(params_path)
        self.weights = np.asarray(data["weights"], dtype=np.float32)
        self.mean = np.asarray(data["mean"], dtype=np.float32)
        self.std = np.asarray(data["std"], dtype=np.float32)
        # Crucial sim-to-real guard: std[33] == 0.0 when command is constant in training
        self.safe_std = np.where(self.std == 0.0, 1.0, self.std).astype(np.float32)
        self.obs_dim = int(self.weights.shape[0])

        self.clock_hz, self.action_scale = _load_policy_metadata(
            params_path, self.obs_dim, clock_hz, action_scale
        )

        expected_dim = 34 + (2 if self.clock_hz else 0)
        if self.obs_dim != expected_dim or self.weights.shape != (expected_dim, 8):
            raise ValueError(
                f"Policy weights shape {self.weights.shape} incompatible with expected "
                f"({expected_dim}, 8) (clock_hz={self.clock_hz})"
            )

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        norm_obs = (obs - self.mean) / self.safe_std
        return np.clip(norm_obs @ self.weights, -1.0, 1.0).astype(np.float32)


class _DummyBraxObj:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


def _reconstruct_jax_array(reconstruct_fn, reconstruct_args, state, *_):
    arr = reconstruct_fn(*reconstruct_args)
    arr.__setstate__(state)
    return np.asarray(arr)


class _BraxPpoUnpickler(pickle._Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        if module == "jax._src.array" and name == "_reconstruct_array":
            return _reconstruct_jax_array
        if module.startswith(("brax.", "jax.", "flax.", "optax.")):
            return _DummyBraxObj
        return super().find_class(module, name)


class PpoPolicy:
    """Pure-NumPy Brax PPO MLP policy (swish + tanh mean), zero JAX dependency."""

    def __init__(self, params_path: Path, clock_hz: Optional[float] = None,
                 action_scale: Optional[float] = None) -> None:
        raw = params_path.read_bytes()
        unpickler = _BraxPpoUnpickler(io.BytesIO(raw))
        try:
            loaded = unpickler.load()
            norm, pol_tree = loaded[0], loaded[1]["params"]
        except (pickle.UnpicklingError, EOFError):
            # Recover normalizer + policy network from memo when trailing value network is truncated
            norm = next(
                v for v in unpickler.memo.values()
                if isinstance(v, _DummyBraxObj) and hasattr(v, "mean") and hasattr(v, "std")
            )
            pol_tree = next(
                v["params"] for v in unpickler.memo.values()
                if isinstance(v, dict) and isinstance(v.get("params"), dict)
                and all(f"hidden_{i}" in v["params"] for i in range(5))
                and v["params"]["hidden_4"]["bias"].shape == (16,)
            )

        self.mean = np.asarray(norm.mean, dtype=np.float32)
        self.std = np.asarray(norm.std, dtype=np.float32)
        self.safe_std = np.where(self.std == 0.0, 1.0, self.std).astype(np.float32)
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f"hidden_{idx}" in pol_tree:
            layer = pol_tree[f"hidden_{idx}"]
            self.layers.append(
                (np.asarray(layer["kernel"], dtype=np.float32),
                 np.asarray(layer["bias"], dtype=np.float32))
            )
            idx += 1

        self.obs_dim = int(self.layers[0][0].shape[0])
        self.clock_hz, self.action_scale = _load_policy_metadata(
            params_path, self.obs_dim, clock_hz, action_scale
        )
        expected_dim = 34 + (2 if self.clock_hz else 0)
        if self.obs_dim != expected_dim or self.layers[-1][1].shape != (16,):
            raise ValueError(
                f"PPO shape mismatch: obs={self.obs_dim} (expected {expected_dim}), "
                f"out={self.layers[-1][1].shape}"
            )

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (obs - self.mean) / self.safe_std
        for kernel, bias in self.layers[:-1]:
            x = x @ kernel + bias
            x = x * (1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))))  # swish/silu
        out = x @ self.layers[-1][0] + self.layers[-1][1]
        return np.tanh(out[:8]).astype(np.float32)


class OpenLoopTablePolicy:
    """Periodic open-loop action table (*_ol_table.npy, shape=(period, 8)) for v3 diagnostics."""

    def __init__(self, table_path: Path, action_scale: Optional[float] = None) -> None:
        self.table = np.asarray(np.load(table_path), dtype=np.float32)
        if self.table.ndim != 2 or self.table.shape[1] != 8 or self.table.shape[0] < 1:
            raise ValueError(f"Expected open-loop table shape (T, 8), got {self.table.shape}")
        _, self.action_scale = _load_policy_metadata(table_path, obs_dim=0, clock_hz=None,
                                                     action_scale=action_scale)

    def act(self, policy_step: int) -> np.ndarray:
        return np.clip(self.table[policy_step % self.table.shape[0]], -1.0, 1.0).astype(np.float32)


def build_obs(state: TxState, jvel_filtered: np.ndarray, last_action: np.ndarray,
              command_speed: float = TARGET_SPEED, step_idx: int = 0,
              clock_hz: Optional[float] = None) -> np.ndarray:
    """Construct exact 34-dim (or 36-dim w/ clock) HandEnv._obs() vector."""
    parts = [
        state.gravity,                       # 3: world [0,0,-1] in IMU frame
        state.gyro_rads,                     # 3: rad/s (-raw - bias)
        state.acc_g,                         # 3: imu_acc / 9.81 (in g)
        state.jpos_rad - HOME_CTRL,          # 8: rad offset from home pose
        jvel_filtered * 0.1,                 # 8: (rad/s) * 0.1
        last_action,                         # 8: previous clipped action in [-1, 1]
        np.array([command_speed / TARGET_SPEED], dtype=np.float32),  # 1
    ]
    if clock_hz:
        angle = 2.0 * math.pi * clock_hz * step_idx * CONTROL_DT
        parts.append(np.array([math.sin(angle), math.cos(angle)], dtype=np.float32))
    obs = np.concatenate(parts).astype(np.float32)
    return obs


def compute_dt_s(t_us_now: int, t_us_prev: Optional[int]) -> float:
    """Compute ESP32 microsecond delta safely handling 32-bit wraparound."""
    if t_us_prev is None:
        return CONTROL_DT
    diff_us = (int(t_us_now) - int(t_us_prev)) & 0xFFFFFFFF
    dt = diff_us * 1e-6
    if dt < 0.004 or dt > 0.10:
        return CONTROL_DT
    return dt


def action_to_target_rad(action: np.ndarray, action_scale: float = ACTION_SCALE) -> np.ndarray:
    return np.clip(HOME_CTRL + action_scale * action, JOINT_MIN_RAD, JOINT_MAX_RAD).astype(np.float32)


class CsvLogger:
    def __init__(self, path: Optional[Path]) -> None:
        self.fp = None
        self.writer = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fp = path.open("w", newline="")
            self.writer = csv.writer(self.fp)
            header = (
                ["t_host", "seq", "t_us", "status_flags"]
                + [f"grav_{k}" for k in "xyz"]
                + [f"gyro_{k}" for k in "xyz"]
                + [f"accg_{k}" for k in "xyz"]
                + [f"jpos_{i}" for i in range(8)]
                + [f"jvel_{i}" for i in range(8)]
                + [f"act_{i}" for i in range(8)]
                + [f"cmd_{i}" for i in range(8)]
            )
            self.writer.writerow(header)

    def log(self, state: TxState, jvel: np.ndarray, action: np.ndarray, cmd: np.ndarray) -> None:
        if self.writer is None:
            return
        self.writer.writerow([
            f"{time.monotonic():.4f}", state.seq, state.t_us, state.status_flags,
            *state.gravity.tolist(), *state.gyro_rads.tolist(), *state.acc_g.tolist(),
            *state.jpos_rad.tolist(), *jvel.tolist(), *action.tolist(), *cmd.tolist(),
        ])

    def close(self) -> None:
        if self.fp is not None:
            self.fp.close()
            self.fp = None


def check_flip_guard(state: TxState, min_upright_z: float) -> bool:
    """Return True if upright; gravity points along [0,0,-1] in body frame so up_z = -gravity[2]."""
    up_z = float(-state.gravity[2])
    return up_z >= min_upright_z


def ramp_to_pose(client: Esp32SerialClient, target_pose: np.ndarray, duration_s: float,
                 stop_flag: list[bool]) -> Optional[TxState]:
    """Soft-start ramp from live feedback pose to target_pose at 50 Hz."""
    first = client.read_state(timeout_s=0.2, drain_latest=True)
    if first is None:
        raise TimeoutError("Lost telemetry before ramp")
    start_pose = np.clip(first.jpos_rad.copy(), JOINT_MIN_RAD, JOINT_MAX_RAD)
    steps = max(1, int(round(duration_s / CONTROL_DT)))
    last_state = first

    for s in range(1, steps + 1):
        if stop_flag[0]:
            return last_state
        alpha = 0.5 * (1.0 - math.cos(math.pi * (s / steps)))
        cmd = start_pose + alpha * (target_pose - start_pose)
        client.send_cmd(CMD_TRACK_RAD, cmd)
        st = client.read_state(timeout_s=0.05, drain_latest=True)
        if st is not None:
            last_state = st
    return last_state


def main() -> int:
    ap = argparse.ArgumentParser(description="AmazingHand ESP32-S3 Sim-to-Real Deploy (Manual Thumb Override)")
    ap.add_argument("--mode", required=True, choices=["check", "home", "cpg", "q", "ars", "ppo", "ol", "sysid"])
    ap.add_argument("--port", default=None, help="Serial port (auto-detects 1a86:55d3 / ttyACM*)")
    ap.add_argument("--duration", type=float, default=20.0, help="Run duration seconds (0 = infinite)")
    ap.add_argument("--ramp-s", type=float, default=1.5, help="Soft-start ramp seconds to start pose")
    ap.add_argument("--rl-fade-s", type=float, default=0.0,
                    help="Optional action fade-in seconds after 10-step HOME hold (default 0.0 matches v3 training)")
    ap.add_argument("--thumb6-deg", type=float, default=DEFAULT_THUMB6_DEG,
                    help="Manual servo angle (0..180 deg, 90=center) for thumb index 6 (default: 65.0)")
    ap.add_argument("--thumb7-deg", type=float, default=DEFAULT_THUMB7_DEG,
                    help="Manual servo angle (0..180 deg, 90=center) for thumb index 7 (default: 115.0)")
    ap.add_argument("--cpg-json", type=Path, default=DEFAULT_CPG_JSON)
    ap.add_argument("--cpg-rank", type=int, default=0, help="0=best gait, or index in 'top'")
    ap.add_argument("--q-json", type=Path, default=DEFAULT_Q_JSON, help="q_learning.json path")
    ap.add_argument("--q-table", type=Path, default=DEFAULT_Q_TABLE, help="q_table.npy path")
    ap.add_argument("--amp-scale", type=float, default=1.0, help="Scale CPG/Q motion amplitude")
    ap.add_argument("--params", type=str, default=None,
                    help="Model path or alias (PPO v3: v3/v3_as045,v3_as050,v3_best,v3_as065,v3_as075,"
                         "v3_s2_as045,v3_s2,v3_s0 | PPO old: ppo_v2_best,d1,ppo | ARS: c2,gentle,clock,noclock)")
    ap.add_argument("--clock-hz", type=float, default=None, help="Optional clock Hz for 36-dim ARS/PPO")
    ap.add_argument("--action-scale", type=float, default=None, help="Override action_scale (auto-read from .json)")
    ap.add_argument("--command", type=float, default=TARGET_SPEED, help="Forward speed command m/s")
    ap.add_argument("--vel-alpha", type=float, default=0.4, help="EMA alpha for jvel derivative")
    ap.add_argument("--min-upright", type=float, default=0.45, help="Flip guard threshold (-grav.z)")
    ap.add_argument("--no-flip-guard", action="store_true", help="Disable tilt cutoff (bench test)")
    ap.add_argument("--allow-uncalibrated", action="store_true", help="Run even if NVS CAL bit=0")
    ap.add_argument("--sysid-ch", type=int, default=0, help="Servo index 0..7 for --mode sysid")
    ap.add_argument("--log", type=Path, default=None, help="Optional CSV output path")
    args = ap.parse_args()

    thumb6_rad = servo_deg_to_rad(args.thumb6_deg)
    thumb7_rad = servo_deg_to_rad(args.thumb7_deg)
    start_pose_target = apply_manual_thumb(HOME_CTRL, thumb6_rad, thumb7_rad)
    print(
        f"[THUMB] Manual override ACTIVE: idx6={args.thumb6_deg:.1f}deg ({thumb6_rad:+.3f}rad), "
        f"idx7={args.thumb7_deg:.1f}deg ({thumb7_rad:+.3f}rad)"
    )

    stop_flag = [False]

    def on_sigint(_sig, _frame) -> None:
        stop_flag[0] = True

    signal.signal(signal.SIGINT, on_sigint)

    feedback_policy: Optional[ArsPolicy | PpoPolicy] = None
    ol_policy: Optional[OpenLoopTablePolicy] = None
    cpg_gait: Optional[dict] = None
    q_policy: Optional[QLearningPolicy] = None
    active_action_scale = ACTION_SCALE
    if args.mode in ("ars", "ppo"):
        if args.params:
            spec = args.params
        elif args.mode == "ppo":
            spec = "v3" if (RESULTS_DIR / PPO_ALIASES["v3"]).exists() else "d1"
        else:
            spec = "gentle"
        params_path = resolve_params_path(spec, mode=args.mode)
        cls = PpoPolicy if args.mode == "ppo" else ArsPolicy
        feedback_policy = cls(params_path, clock_hz=args.clock_hz, action_scale=args.action_scale)
        active_action_scale = feedback_policy.action_scale
        print(
            f"[INFO] Loaded {args.mode.upper()} policy: {params_path.name} "
            f"(obs={feedback_policy.obs_dim}, clock={feedback_policy.clock_hz}, "
            f"action_scale={feedback_policy.action_scale}, rl_fade_s={args.rl_fade_s})"
        )
    elif args.mode == "ol":
        if not args.params:
            raise SystemExit("[ERROR] --mode ol requires --params <table.npy or name>")
        table_path = resolve_params_path(args.params, mode="ol")
        ol_policy = OpenLoopTablePolicy(table_path, action_scale=args.action_scale)
        active_action_scale = ol_policy.action_scale
        print(
            f"[INFO] Loaded OL table: {table_path.name} "
            f"(period={ol_policy.table.shape[0]} steps, action_scale={ol_policy.action_scale})"
        )
    elif args.mode == "cpg":
        cpg_data = json.loads(args.cpg_json.read_text())
        cpg_gait = cpg_data["best"]["gait"] if args.cpg_rank == 0 else cpg_data["top"][args.cpg_rank]["gait"]
        print(f"[INFO] Loaded CPG gait: {cpg_gait} (amp_scale={args.amp_scale})")
    elif args.mode == "q":
        q_policy = QLearningPolicy(args.q_json, args.q_table)
        print(
            f"[INFO] Loaded Q-learning: {args.q_table.name} states={q_policy.q_table.shape[0]} "
            f"base_freq={q_policy.current_gait()['freq']} Hz (amp_scale={args.amp_scale})"
        )

    logger = CsvLogger(args.log)
    try:
        with Esp32SerialClient(port=args.port) as client:
            print(f"[SERIAL] Connected to {client.port_name} @ 500000 baud. Switching to binary...")
            ack = client.enter_binary()
            print(
                f"[ACK] PCA={ack.pca_ok} IMU={ack.imu_ok} CAL={ack.calibrated} "
                f"grav=[{ack.gravity[0]:+.3f},{ack.gravity[1]:+.3f},{ack.gravity[2]:+.3f}]"
            )
            if not ack.pca_ok or not ack.imu_ok:
                print("[ERROR] Hardware missing (PCA9685 or GY-521 not ready). Aborting.")
                return 1
            if args.mode != "check" and not ack.calibrated and not args.allow_uncalibrated:
                print("[ERROR] Servo NVS calibration flag is OFF. Run 'autocal' in ASCII mode first "
                      "(or pass --allow-uncalibrated).")
                return 1

            if args.mode != "check":
                print(
                    f"[RAMP] Moving smoothly to HOME(0..5) + thumb({args.thumb6_deg:.0f},{args.thumb7_deg:.0f})deg "
                    f"over {args.ramp_s:.1f}s..."
                )
                ramp_to_pose(client, start_pose_target, args.ramp_s, stop_flag)

            jpos_prev: Optional[np.ndarray] = None
            t_us_prev: Optional[int] = None
            jvel_filt = np.zeros(8, dtype=np.float32)
            last_action = np.zeros(8, dtype=np.float32)

            start_t = time.monotonic()
            last_print_t = 0.0
            step_idx = 0
            zeros = np.zeros(8, dtype=np.float32)

            while not stop_flag[0]:
                if args.duration > 0 and (time.monotonic() - start_t) >= args.duration:
                    break

                state = client.read_state(timeout_s=0.06, drain_latest=True)
                if state is None:
                    print("[WARN] Missed telemetry frame")
                    continue

                dt = compute_dt_s(state.t_us, t_us_prev)
                if jpos_prev is not None:
                    raw_vel = np.clip((state.jpos_rad - jpos_prev) / dt, -14.0, 14.0)
                    jvel_filt = args.vel_alpha * raw_vel + (1.0 - args.vel_alpha) * jvel_filt
                jpos_prev = state.jpos_rad.copy()
                t_us_prev = state.t_us

                if args.mode != "check" and not args.no_flip_guard:
                    if not check_flip_guard(state, args.min_upright):
                        print(f"[SAFETY] Flip guard tripped (-grav.z = {-state.gravity[2]:.3f} < {args.min_upright})! Stopping PWM.")
                        break

                if args.mode == "check":
                    cmd_mode = CMD_ESTOP
                    action = zeros
                    target_rad = zeros
                elif args.mode == "home":
                    # Use CMD_TRACK_RAD (not CMD_HOLD_HOME) so ESP32 respects manual thumb angles on indices 6..7
                    cmd_mode = CMD_TRACK_RAD
                    action = zeros.copy()
                    target_rad = start_pose_target.copy()
                elif args.mode == "cpg":
                    cmd_mode = CMD_TRACK_RAD
                    t_elapsed = step_idx * CONTROL_DT
                    fade = min(1.0, t_elapsed / 1.0)
                    cycles = float(cpg_gait["freq"]) * t_elapsed
                    action = cpg_policy_at(cpg_gait, cycles, amp_scale=args.amp_scale * fade)
                    target_rad = action_to_target_rad(action)
                elif args.mode == "q":
                    cmd_mode = CMD_TRACK_RAD
                    action = q_policy.step(state, amp_scale=args.amp_scale)
                    target_rad = action_to_target_rad(action)
                elif args.mode in ("ars", "ppo"):
                    cmd_mode = CMD_TRACK_RAD
                    policy_step = max(0, step_idx - 10)
                    obs = build_obs(
                        state, jvel_filt, last_action,
                        command_speed=args.command, step_idx=policy_step,
                        clock_hz=feedback_policy.clock_hz,
                    )
                    # Hold initial pose cleanly for 10 steps (0.2s) before closing feedback loop
                    if step_idx < 10:
                        action = zeros.copy()
                    else:
                        action = feedback_policy(obs)
                        if args.rl_fade_s > 0.0:
                            fade = min(1.0, ((policy_step + 1) * CONTROL_DT) / args.rl_fade_s)
                            action = (action * fade).astype(np.float32)
                    target_rad = action_to_target_rad(action, action_scale=feedback_policy.action_scale)
                elif args.mode == "ol":
                    cmd_mode = CMD_TRACK_RAD
                    action = zeros.copy() if step_idx < 10 else ol_policy.act(step_idx - 10)
                    target_rad = action_to_target_rad(action, action_scale=ol_policy.action_scale)
                else:  # sysid chirp
                    cmd_mode = CMD_TRACK_RAD
                    t_elapsed = step_idx * CONTROL_DT
                    freq = 0.5 + 3.5 * min(1.0, t_elapsed / max(1.0, args.duration))
                    chirp = 0.4 * math.sin(2.0 * math.pi * freq * t_elapsed)
                    action = zeros.copy()
                    action[args.sysid_ch] = np.clip(chirp / ACTION_SCALE, -1.0, 1.0)
                    target_rad = action_to_target_rad(action)

                # Apply manual thumb override on indices 6 & 7 for all active tracking modes
                if args.mode != "check":
                    target_rad = apply_manual_thumb(target_rad, thumb6_rad, thumb7_rad)
                    action = np.array(action, dtype=np.float32, copy=True)
                    action[6:8] = np.clip(
                        (target_rad[6:8] - HOME_CTRL[6:8]) / active_action_scale, -1.0, 1.0
                    )

                client.send_cmd(cmd_mode, target_rad)
                logger.log(state, jvel_filt, action, target_rad)

                last_action = action
                step_idx += 1

                now_t = time.monotonic()
                if now_t - last_print_t >= 0.2:
                    last_print_t = now_t
                    home_err = float(np.max(np.abs(state.jpos_rad - start_pose_target)))
                    cmd_max_deg = float(np.degrees(np.max(np.abs(target_rad[:6] - HOME_CTRL[:6]))))
                    t6_meas = rad_to_servo_deg(state.jpos_rad[6])
                    t7_meas = rad_to_servo_deg(state.jpos_rad[7])
                    print(
                        f"[{args.mode.upper():5s} t={now_t - start_t:5.1f}s] seq={state.seq:5d} "
                        f"grav=[{state.gravity[0]:+.2f},{state.gravity[1]:+.2f},{state.gravity[2]:+.2f}] "
                        f"f0-5_max={cmd_max_deg:4.1f}deg thumb=({t6_meas:5.1f},{t7_meas:5.1f})deg "
                        f"err={home_err:.3f} crc_err={client.crc_errors} wdt={state.wdt_trip}"
                    )

            print("[STOP] Disabling PCA9685 OE & returning ESP32-S3 to ASCII mode...")
    finally:
        logger.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
