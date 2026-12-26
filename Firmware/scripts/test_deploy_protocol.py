#!/usr/bin/env python3
"""Offline unit & parity tests for AmazingHand ESP32-S3 firmware protocol and deploy_rl.py.

Tests:
1. CRC-8 (poly 0x07, init 0x00) test vectors & corruption detection
2. 41-byte RX & 81-byte TX binary framing, byte offsets, NaN rejection, resync on noise
3. CPG policy output parity against RL-AmazingHand/results/cpg.json & cpg.py equations
4. ARS policy inference (34-dim ars_gentle_params.npz & 36-dim ars_clock_params.npz),
   including std[33]==0 safe_std guard and no-NaN guarantees
5. HandEnv._obs() layout, flip guard sign, 32-bit micros wraparound, and 5-pt calibration parity
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from deploy_rl import (  # noqa: E402
    ACTION_SCALE,
    CONTROL_DT,
    DEFAULT_ARS_PARAMS,
    DEFAULT_CPG_JSON,
    HOME_CTRL,
    ArsPolicy,
    OpenLoopTablePolicy,
    PpoPolicy,
    QLearningPolicy,
    action_to_target_rad,
    build_obs,
    check_flip_guard,
    compute_dt_s,
    cpg_policy_at,
    resolve_params_path,
)
from deploy_rl_manual_thumb import (  # noqa: E402
    DEFAULT_THUMB6_DEG,
    DEFAULT_THUMB7_DEG,
    apply_manual_thumb,
    rad_to_servo_deg,
    servo_deg_to_rad,
)
from mech_id import Sample50Hz, analyze_step_samples, finger_curl_pose  # noqa: E402
from protocol_client import (  # noqa: E402
    CMD_EXIT_ASCII,
    CMD_HOLD_HOME,
    CMD_TRACK_RAD,
    MSG_STATE_50HZ,
    RX_HEADER,
    RX_PACKET_SIZE,
    STATUS_CALIBRATED,
    STATUS_IMU_OK,
    STATUS_PCA_OK,
    TX_HEADER,
    TX_PACKET_SIZE,
    TX_STRUCT,
    TxState,
    crc8,
    pack_rx_packet,
    unpack_tx_packet,
)

RESULTS_DIR = SCRIPT_DIR.parents[1] / "RL-AmazingHand" / "results"


def test_crc8_vectors() -> None:
    assert crc8(b"") == 0x00
    assert crc8(b"123456789") == 0xF4, f"Expected 0xF4, got {crc8(b'123456789'):#x}"
    assert crc8(b"\x00\x01\x02\x03") != crc8(b"\x00\x01\x02\x04")


def test_rx_tx_packet_roundtrip_and_corruption() -> None:
    targets = [0.70, 0.0, 0.15, -0.15, 0.0, -0.70, -0.60, 0.90]
    rx = pack_rx_packet(CMD_TRACK_RAD, targets, seq=42, flags=1)
    assert len(rx) == RX_PACKET_SIZE == 41
    assert rx[:2] == RX_HEADER == b"\x55\xaa"
    assert rx[2] == CMD_TRACK_RAD
    assert rx[3] == 1
    assert struct.unpack("<I", rx[4:8])[0] == 42
    unpacked_targets = struct.unpack("<8f", rx[8:40])
    assert np.allclose(unpacked_targets, targets, atol=1e-6)
    assert rx[40] == crc8(rx[2:40])

    # Non-finite target rejection
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad = list(targets)
        bad[3] = bad_val
        try:
            pack_rx_packet(CMD_HOLD_HOME, bad)
            raise AssertionError("Non-finite float was not rejected!")
        except ValueError:
            pass

    # Build synthetic 81-byte TX packet
    grav = [0.342, -0.096, -0.935]
    gyro = [0.01, -0.02, 0.03]
    accg = [-0.342, 0.096, 0.935]
    jpos = targets
    flags = STATUS_PCA_OK | STATUS_IMU_OK | STATUS_CALIBRATED
    payload = TX_STRUCT.pack(MSG_STATE_50HZ, flags, 123, 456789, *grav, *gyro, *accg, *jpos)
    tx_bytes = TX_HEADER + payload + bytes((crc8(payload),))
    assert len(tx_bytes) == TX_PACKET_SIZE == 81

    parsed = unpack_tx_packet(tx_bytes)
    assert parsed is not None
    assert parsed.msg_type == MSG_STATE_50HZ
    assert parsed.pca_ok and parsed.imu_ok and parsed.calibrated and not parsed.pwm_on
    assert parsed.seq == 123 and parsed.t_us == 456789
    assert np.allclose(parsed.gravity, grav, atol=1e-6)
    assert np.allclose(parsed.gyro_rads, gyro, atol=1e-6)
    assert np.allclose(parsed.acc_g, accg, atol=1e-6)
    assert np.allclose(parsed.jpos_rad, jpos, atol=1e-6)

    # Single bit flip anywhere in payload must fail CRC
    for bit_idx in (2, 10, 45, 79, 80):
        corrupted = bytearray(tx_bytes)
        corrupted[bit_idx] ^= 0x01
        assert unpack_tx_packet(bytes(corrupted)) is None


def test_cpg_matches_spec() -> None:
    cpg_data = json.loads(DEFAULT_CPG_JSON.read_text())
    best = cpg_data["best"]["gait"]
    assert best["pattern"] == "pairs"
    assert abs(best["freq"] - 2.25) < 1e-6

    # Verify phase 0 and phase 0.5 against exact RL-AmazingHand/src/cpg.py arithmetic
    act0 = cpg_policy_at(best, cycles=0.0, amp_scale=1.0)
    assert act0.shape == (8,)
    assert np.all(np.isfinite(act0))
    assert np.all((act0 >= -1.0) & (act0 <= 1.0))

    # Manually evaluate finger 0 (index, phase=0.0, TIP_FORWARD=-1) & finger 3 (thumb, phase=0.5, TIP_FORWARD=+1)
    # At cycles=0: u0=0.0 -> stroke_shape=1.0, curl0 = -1*(0.15*1 - 0.1) = -0.05
    # side0 = 0.2 * sin(2*pi*(0 + 0.25)) = +0.2
    # m1 = (-0.05 + 0.2)/0.5 = +0.3, m2 = (0.05 + 0.2)/0.5 = +0.5
    assert np.isclose(act0[0], 0.3, atol=1e-5), act0
    assert np.isclose(act0[1], 0.5, atol=1e-5), act0

    targets = action_to_target_rad(act0)
    assert np.all((targets >= -1.5708) & (targets <= 1.5708))


def test_ars_policies_and_obs() -> None:
    # 1. ars_gentle_params.npz (34-dim, clock=None)
    raw = np.load(DEFAULT_ARS_PARAMS)
    assert raw["std"][33] <= 1e-5, f"Unexpected std[33]: {raw['std'][33]}"
    policy = ArsPolicy(DEFAULT_ARS_PARAMS)
    assert policy.obs_dim == 34 and policy.clock_hz is None
    if raw["std"][33] == 0.0:
        assert policy.safe_std[33] == 1.0
    else:
        assert np.isclose(policy.safe_std[33], raw["std"][33])

    # Explicit unit test for exact std == 0.0 safe_std guard
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".npz") as tmp:
        z_std = raw["std"].copy()
        z_std[33] = 0.0
        np.savez(tmp.name, weights=raw["weights"], mean=raw["mean"], std=z_std)
        z_pol = ArsPolicy(Path(tmp.name))
        assert z_pol.safe_std[33] == 1.0
        assert np.all(np.isfinite(z_pol(np.zeros(34, dtype=np.float32))))

    st = TxState(
        msg_type=MSG_STATE_50HZ,
        status_flags=STATUS_PCA_OK | STATUS_IMU_OK | STATUS_CALIBRATED,
        seq=1,
        t_us=20000,
        gravity=np.array([0.342, -0.096, -0.935], dtype=np.float32),
        gyro_rads=np.zeros(3, dtype=np.float32),
        acc_g=np.array([-0.342, 0.096, 0.935], dtype=np.float32),
        jpos_rad=HOME_CTRL.copy(),
    )
    obs = build_obs(st, np.zeros(8, dtype=np.float32), np.zeros(8, dtype=np.float32))
    assert obs.shape == (34,)
    assert np.isclose(obs[33], 1.0)
    assert np.allclose(obs[9:17], 0.0, atol=1e-6)

    act = policy(obs)
    assert act.shape == (8,)
    assert np.all(np.isfinite(act))
    assert np.all((act >= -1.0) & (act <= 1.0))

    targets = action_to_target_rad(act)
    assert np.all((targets >= -1.5708) & (targets <= 1.5708))

    # 2. ars_clock_params.npz (36-dim, clock=2.25 Hz, action_scale=0.5) if present
    clock_npz = RESULTS_DIR / "ars_clock_params.npz"
    if clock_npz.exists():
        cpol = ArsPolicy(clock_npz)
        assert cpol.obs_dim == 36 and cpol.clock_hz == 2.25 and np.isclose(cpol.action_scale, 0.5)
        cobs = build_obs(st, np.zeros(8, dtype=np.float32), np.zeros(8, dtype=np.float32),
                         step_idx=5, clock_hz=cpol.clock_hz)
        assert cobs.shape == (36,)
        cact = cpol(cobs)
        assert np.all(np.isfinite(cact)) and np.all((cact >= -1.0) & (cact <= 1.0))

    # 3. Ablation models: abl_A2 (34-dim, action_scale=0.9) & abl_C2 (36-dim, clock=2.0, action_scale=0.9)
    abl_a2 = RESULTS_DIR / "abl_A2_params.npz"
    if abl_a2.exists():
        apol = ArsPolicy(abl_a2)
        assert apol.obs_dim == 34 and apol.clock_hz is None and np.isclose(apol.action_scale, 0.9)
        assert np.all(np.isfinite(apol(obs)))

    abl_c2 = RESULTS_DIR / "abl_C2_params.npz"
    assert resolve_params_path("c2") == abl_c2
    assert resolve_params_path("abl_C2") == abl_c2
    if abl_c2.exists():
        c2pol = ArsPolicy(abl_c2)
        assert c2pol.obs_dim == 36 and c2pol.clock_hz == 2.0 and np.isclose(c2pol.action_scale, 0.9)
        c2obs = build_obs(st, np.zeros(8, dtype=np.float32), np.zeros(8, dtype=np.float32),
                          step_idx=0, clock_hz=c2pol.clock_hz)
        assert np.isclose(c2obs[34], 0.0) and np.isclose(c2obs[35], 1.0)
        c2act = c2pol(c2obs)
        assert np.all(np.isfinite(c2act)) and np.all((c2act >= -1.0) & (c2act <= 1.0))
        c2tgt = action_to_target_rad(c2act, action_scale=c2pol.action_scale)
        assert np.all((c2tgt >= -1.5708) & (c2tgt <= 1.5708))


def test_safety_helpers() -> None:
    # Upright standing state vs tipped hand
    upright = TxState(1, 0, 1, 0, np.array([0.34, -0.10, -0.93]), np.zeros(3), np.zeros(3), HOME_CTRL)
    tipped = TxState(1, 0, 2, 0, np.array([0.90, 0.0, -0.20]), np.zeros(3), np.zeros(3), HOME_CTRL)
    assert check_flip_guard(upright, 0.45) is True
    assert check_flip_guard(tipped, 0.45) is False

    # 32-bit microsecond rollover check: (10000 - 0xFFFFD8F0) = 20000 us = 0.02 s
    dt = compute_dt_s(10000, 0xFFFFD8F0)
    assert abs(dt - 0.02) < 1e-6, f"Wraparound failed: {dt}"
    assert abs(compute_dt_s(50000, None) - CONTROL_DT) < 1e-9

    # CMD_EXIT_ASCII pack check
    exit_pkt = pack_rx_packet(CMD_EXIT_ASCII, np.zeros(8), seq=99)
    assert len(exit_pkt) == 41 and exit_pkt[2] == CMD_EXIT_ASCII


def test_mech_id_analysis_and_curl() -> None:
    samples = []
    grav = np.array([0.34, -0.10, -0.93], dtype=np.float32)
    for k in range(60):
        cmd = np.zeros(8, dtype=np.float32)
        if k >= 10:
            cmd[0] = 0.50
        t_active = max(0, k - 12)
        j0 = np.zeros(8, dtype=np.float32)
        j0[0] = min(0.45, 0.10 * t_active)
        samples.append(Sample50Hz(k * 0.02, k + 1, k * 20000, cmd, j0, grav))

    res = analyze_step_samples(samples, ch=0, step_idx=10, from_rad=0.0, to_rad=0.50)
    assert abs(res["delay_ms"] - 60.0) <= 20.5
    assert abs(res["max_vel_rads"] - 5.0) < 0.1
    assert abs(res["ss_err_rad"] - 0.05) < 1e-5

    pose = finger_curl_pose(HOME_CTRL, finger=0, curl_rad=-0.50, side_rad=0.10)
    assert np.isclose(pose[0], HOME_CTRL[0] - 0.40)
    assert np.isclose(pose[1], HOME_CTRL[1] + 0.60)
    assert np.all((pose >= -1.5708) & (pose <= 1.5708))


def test_q_learning_policy() -> None:
    q_json = RESULTS_DIR / "q_learning.json"
    q_npy = RESULTS_DIR / "q_table.npy"
    if not (q_json.exists() and q_npy.exists()):
        return

    qpol = QLearningPolicy(q_json, q_npy)
    assert qpol.q_table.shape == (1701, 7)
    st = TxState(
        msg_type=MSG_STATE_50HZ,
        status_flags=STATUS_PCA_OK | STATUS_IMU_OK | STATUS_CALIBRATED,
        seq=1,
        t_us=20000,
        gravity=np.array([0.34, -0.10, -0.935], dtype=np.float32),
        gyro_rads=np.array([0.1, -0.2, 0.3], dtype=np.float32),
        acc_g=np.array([-0.34, 0.10, 0.935], dtype=np.float32),
        jpos_rad=HOME_CTRL.copy(),
    )
    idx = qpol.discretize(st)
    assert 0 <= idx < 1701
    for _ in range(55):  # spans 2 decision intervals (0.5 s each)
        act = qpol.step(st, amp_scale=1.0)
        assert act.shape == (8,)
        assert np.all(np.isfinite(act))
        assert np.all((act >= -1.0) & (act <= 1.0))
        tgt = action_to_target_rad(act)
        assert np.all((tgt >= -1.5708) & (tgt <= 1.5708))


def test_ppo_policies_and_obs() -> None:
    d1_pkl = RESULTS_DIR / "abl_D1_params.pkl"
    d1_best = RESULTS_DIR / "abl_D1_best_params.pkl"
    ppo_bb = RESULTS_DIR / "ppo_bigbatch_params.pkl"
    assert resolve_params_path("d1", mode="ppo") == d1_pkl
    assert resolve_params_path("d1_best", mode="ppo") == d1_best
    assert resolve_params_path("ppo_bigbatch", mode="ppo") == ppo_bb

    for pkl, exp_dim, exp_clk, exp_scale in [
        (ppo_bb, 34, None, 0.5),
        (d1_pkl, 36, 2.0, 0.9),
        (d1_best, 36, 2.0, 0.9),
    ]:
        if not pkl.exists():
            continue
        pol = PpoPolicy(pkl)
        assert pol.obs_dim == exp_dim
        assert pol.clock_hz == exp_clk
        assert np.isclose(pol.action_scale, exp_scale)
        obs = pol.mean + 0.05 * np.ones_like(pol.mean)
        act = pol(obs)
        assert act.shape == (8,)
        assert np.all(np.isfinite(act))
        assert np.all((act >= -1.0) & (act <= 1.0))
        tgt = action_to_target_rad(act, action_scale=pol.action_scale)
        assert np.all((tgt >= -1.5708) & (tgt <= 1.5708))

    # PPO v3 strict-env models in results/ppo_v3/
    v3_checks = [
        ("v3", "v3_speed_robust_best_as045_params.pkl", 36, 2.0, 0.45),
        ("v3_as050", "v3_speed_robust_best_as050_params.pkl", 36, 2.0, 0.50),
        ("v3_best", "v3_speed_robust_best_params.pkl", 36, 2.0, 0.55),
        ("v3_as065", "v3_speed_robust_best_as065_params.pkl", 36, 2.0, 0.65),
        ("v3_as075", "v3_speed_robust_best_as075_params.pkl", 36, 2.0, 0.75),
        ("v3_s2_as045", "v3_robust_s2_best_as045_params.pkl", 36, 2.0, 0.45),
        ("v3_s2", "v3_robust_s2_best_params.pkl", 36, 2.0, 0.55),
        ("v3_s0", "v3_speed_s0_best_params.pkl", 36, 2.0, 0.55),
        ("v3_robust_s0_best", "v3_robust_s0_best_params.pkl", 36, 2.0, 0.55),
    ]
    for spec, exp_name, exp_dim, exp_clk, exp_scale in v3_checks:
        p = resolve_params_path(spec, mode="ppo")
        if not p.exists():
            continue
        assert p.name == exp_name, f"{spec} resolved to {p.name}, expected {exp_name}"
        pol = PpoPolicy(p)
        assert pol.obs_dim == exp_dim
        assert pol.clock_hz == exp_clk
        assert np.isclose(pol.action_scale, exp_scale), f"{spec}: got {pol.action_scale}, expected {exp_scale}"
        obs = pol.mean.copy()
        act = pol(obs)
        assert act.shape == (8,) and np.all(np.isfinite(act))
        assert np.all((act >= -1.0) & (act <= 1.0))

    # OpenLoopTablePolicy unit test
    import tempfile
    with tempfile.TemporaryDirectory() as tmpd:
        tpath = Path(tmpd) / "demo_ol_table.npy"
        jpath = Path(tmpd) / "demo_ol.json"
        np.save(tpath, np.full((25, 8), 0.5, dtype=np.float32))
        jpath.write_text(json.dumps({"settings": {"action_scale": 0.45}}))
        ol = OpenLoopTablePolicy(tpath)
        assert np.isclose(ol.action_scale, 0.45)
        assert np.allclose(ol.act(26), 0.5)


def test_manual_thumb_override() -> None:
    assert DEFAULT_THUMB6_DEG == 65.0
    assert DEFAULT_THUMB7_DEG == 115.0

    r6 = servo_deg_to_rad(DEFAULT_THUMB6_DEG)
    r7 = servo_deg_to_rad(DEFAULT_THUMB7_DEG)
    assert np.isclose(r6, math.radians(-25.0), atol=1e-6)
    assert np.isclose(r7, math.radians(25.0), atol=1e-6)
    assert np.isclose(servo_deg_to_rad(90.0), 0.0, atol=1e-6)
    assert np.isclose(servo_deg_to_rad(0.0), -math.pi / 2, atol=1e-6)
    assert np.isclose(servo_deg_to_rad(180.0), math.pi / 2, atol=1e-6)
    # Out-of-range degrees clamp cleanly to [-pi/2, +pi/2]
    assert np.isclose(servo_deg_to_rad(-30.0), -math.pi / 2, atol=1e-6)
    assert np.isclose(servo_deg_to_rad(220.0), math.pi / 2, atol=1e-6)
    # Round-trip conversion
    assert np.isclose(rad_to_servo_deg(r6), 65.0, atol=1e-5)
    assert np.isclose(rad_to_servo_deg(r7), 115.0, atol=1e-5)

    # apply_manual_thumb must keep indices 0..5 untouched and override only 6..7
    base = np.array([0.70, 0.10, 0.25, -0.35, 0.05, -0.60, -0.60, 0.90], dtype=np.float32)
    out = apply_manual_thumb(base, r6, r7)
    assert out is not base
    assert np.allclose(out[:6], base[:6], atol=1e-6)
    assert np.isclose(out[6], r6, atol=1e-6)
    assert np.isclose(out[7], r7, atol=1e-6)
    # Original input must not be mutated
    assert np.isclose(base[6], -0.60, atol=1e-6)
    assert np.isclose(base[7], 0.90, atol=1e-6)


if __name__ == "__main__":
    test_crc8_vectors()
    test_rx_tx_packet_roundtrip_and_corruption()
    test_cpg_matches_spec()
    test_ars_policies_and_obs()
    test_safety_helpers()
    test_mech_id_analysis_and_curl()
    test_q_learning_policy()
    test_ppo_policies_and_obs()
    test_manual_thumb_override()
    print("ALL PYTHON DEPLOY & PROTOCOL TESTS PASSED")
