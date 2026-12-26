"""Otomatis mencari keyframe "home" yang benar-benar stabil (tahan diam 10 detik,
tahan ayunan jari, tahan noise aksi RL, dan tahan dorongan ringan) lalu
memperbarui world.xml (dengan backup world.xml.bak).

Jalankan dari folder proyek:
    ./venv/bin/python scripts/auto_keyframe.py
"""

import pathlib
import re

import mujoco
import numpy as np

BASE_DIR = pathlib.Path(__file__).parent.parent.resolve()
WORLD_XML = BASE_DIR / "world.xml"

model = mujoco.MjModel.from_xml_path(str(WORLD_XML))
data = mujoco.MjData(model)

TIP_NAMES = ["fingertip_index", "fingertip_middle", "fingertip_ring", "fingertip_thumb"]
TIP_IDS = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) for n in TIP_NAMES]
PALM_ID = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "palm")
IMU_ID = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
PROX_BODIES = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{f}_proximal")
    for f in ["index", "middle", "ring", "thumb"]
]


def fmt(arr):
    return " ".join(f"{v:.10g}" for v in arr)


def get_floor_contacts(m, d):
    geoms = set()
    for c in range(d.ncon):
        con = d.contact[c]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
        geoms.add(g2 if g1 == "lantai" else g1)
    return geoms


def hull_margin(pts2d, com2d):
    pts = sorted(map(tuple, pts2d))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return -1.0

    min_d = 1e9
    for i in range(len(hull)):
        a = np.array(hull[i])
        b = np.array(hull[(i + 1) % len(hull)])
        e = b - a
        L = float(np.linalg.norm(e))
        if L < 1e-9:
            return -1.0
        n = np.array([-e[1], e[0]]) / L
        d = float(np.dot(com2d - a, n))
        if d < min_d:
            min_d = d
    return min_d


def eval_ctrl(ctrl):
    # 1. Pose kinematik tanpa gravitasi
    mujoco.mj_resetData(model, data)
    model.opt.gravity[:] = 0.0
    data.qpos[:3] = [0.0, 0.0, 1.0]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.ctrl[:] = ctrl
    for _ in range(300):
        data.qpos[:3] = [0.0, 0.0, 1.0]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[:6] = 0.0
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    p0 = data.xpos[1].copy()
    tips = np.array([data.site_xpos[i] - p0 for i in TIP_IDS])
    palm_local = data.site_xpos[PALM_ID] - p0

    centroid = tips.mean(axis=0)
    _, _, vt = np.linalg.svd(tips - centroid)
    n_up = vt[-1]
    if np.dot(n_up, palm_local - centroid) < 0:
        n_up = -n_up

    fwd_hint = tips[1] - palm_local
    fwd = fwd_hint - np.dot(fwd_hint, n_up) * n_up
    norm_fwd = float(np.linalg.norm(fwd))
    if norm_fwd < 1e-6:
        return None
    fwd /= norm_fwd
    left = np.cross(n_up, fwd)
    R = np.vstack([fwd, left, n_up])

    tips_w = (R @ tips.T).T
    palm_w = R @ palm_local
    z_shift = 0.0085 - float(np.min(tips_w[:, 2]))

    q_root = np.zeros(4)
    mujoco.mju_mat2Quat(q_root, R.flatten())
    root_pos = np.array([-palm_w[0], -palm_w[1], z_shift])
    q_fingers = data.qpos[7:].copy()

    # 2. Settle fisika penuh 4 detik dengan gravitasi aktif
    model.opt.gravity[:] = [0.0, 0.0, -9.81]
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = root_pos
    data.qpos[3:7] = q_root
    data.qpos[7:] = q_fingers
    data.qvel[:] = 0.0
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
    for _ in range(2000):
        mujoco.mj_step(model, data)
        if np.any(np.isnan(data.qpos)):
            return None

    # Pusatkan palm XY ke (0, 0) lalu settle 1 detik lagi
    mujoco.mj_forward(model, data)
    palm_xy = data.site_xpos[PALM_ID][:2].copy()
    data.qpos[0] -= palm_xy[0]
    data.qpos[1] -= palm_xy[1]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    R_imu = data.site_xmat[IMU_ID].reshape(3, 3)
    imu_up_z = float(R_imu[2, 2])
    palm_z = float(data.site_xpos[PALM_ID][2])
    min_prox_z = float(min(data.xpos[b][2] for b in PROX_BODIES))
    tips_s = np.array([data.site_xpos[i] for i in TIP_IDS])
    com_s = data.subtree_com[1]
    margin = hull_margin(tips_s[:, :2], com_s[:2])
    max_qvel = float(np.max(np.abs(data.qvel)))
    max_frc = float(np.max(np.abs(data.actuator_force)))

    con_geoms = get_floor_contacts(model, data)
    palm_hit = "palm_col" in con_geoms
    fingers_touching = sum(
        1
        for f in ["index", "middle", "ring", "thumb"]
        if (f"{f}_tip_pad" in con_geoms or f"{f}_distal_col" in con_geoms)
    )
    tip_pads = sorted([g for g in con_geoms if "tip_pad" in g])
    max_eq = max(
        float(
            np.linalg.norm(
                data.site_xpos[model.eq_obj1id[e]] - data.site_xpos[model.eq_obj2id[e]]
            )
        )
        for e in range(model.neq)
    )
    qpos_saved = data.qpos.copy()

    # Saring cepat kandidat yang sudah tidak stabil secara statis
    if palm_hit or imu_up_z < 0.85 or palm_z < 0.095 or max_qvel > 0.005 or margin < 0.008 or fingers_touching < 4:
        return None

    # 3a. Uji ayunan jari bergantian (±0.15 rad @ 2 Hz selama 1.5 detik)
    def reset_to_saved():
        mujoco.mj_resetData(model, data)
        data.qpos[:] = qpos_saved
        data.qvel[:] = 0.0
        data.ctrl[:] = ctrl
        mujoco.mj_forward(model, data)

    reset_to_saved()
    survives_wave = True
    min_up_wave = 1.0
    for s in range(750):
        t = s * model.opt.timestep
        w = 0.15 * np.sin(2.0 * np.pi * 2.0 * t)
        c = ctrl.copy()
        c[0] += w; c[1] -= w
        c[4] += w; c[5] -= w
        c[2] -= w; c[3] += w
        c[6] -= w; c[7] += w
        data.ctrl[:] = np.clip(c, -1.57, 1.57)
        mujoco.mj_step(model, data)
        up = float(data.site_xmat[IMU_ID].reshape(3, 3)[2, 2])
        min_up_wave = min(min_up_wave, up)
        if "palm_col" in get_floor_contacts(model, data):
            survives_wave = False
    if min_up_wave < 0.75:
        survives_wave = False

    # 3b. Uji noise aksi RL acak (±0.12 rad @ 50 Hz selama 2 detik)
    reset_to_saved()
    rng = np.random.default_rng(42)
    survives_noise = True
    min_up_noise = 1.0
    for _ in range(100):
        data.ctrl[:] = np.clip(ctrl + rng.uniform(-0.12, 0.12, size=8), -1.57, 1.57)
        for _ in range(10):
            mujoco.mj_step(model, data)
        up = float(data.site_xmat[IMU_ID].reshape(3, 3)[2, 2])
        min_up_noise = min(min_up_noise, up)
        if "palm_col" in get_floor_contacts(model, data):
            survives_noise = False
    if min_up_noise < 0.75:
        survives_noise = False

    # 3c. Uji dorongan ke 4 arah (+X, -X, +Y, -Y) sebesar 0.08 m/s
    survives_push = True
    for dv in ([0.08, 0.0], [-0.08, 0.0], [0.0, 0.08], [0.0, -0.08]):
        reset_to_saved()
        data.qvel[0] = dv[0]
        data.qvel[1] = dv[1]
        for _ in range(1000):
            mujoco.mj_step(model, data)
            if "palm_col" in get_floor_contacts(model, data):
                survives_push = False
                break
        up = float(data.site_xmat[IMU_ID].reshape(3, 3)[2, 2])
        if up < 0.80:
            survives_push = False

    return {
        "qpos": qpos_saved,
        "ctrl": ctrl.copy(),
        "palm_z": palm_z,
        "min_prox_z": min_prox_z,
        "imu_up_z": imu_up_z,
        "margin": margin,
        "max_qvel": max_qvel,
        "max_frc": max_frc,
        "max_eq": max_eq,
        "tip_pads": tip_pads,
        "con_geoms": sorted(con_geoms),
        "survives_wave": survives_wave,
        "min_up_wave": min_up_wave,
        "survives_noise": survives_noise,
        "min_up_noise": min_up_noise,
        "survives_push": survives_push,
        "max_ctrl": float(np.max(np.abs(ctrl))),
    }


def tulis_ke_world(qpos, ctrl):
    key_xml = (
        '    <key name="home"\n'
        f'         qpos="{fmt(qpos)}"\n'
        f'         ctrl="{fmt(ctrl)}"/>'
    )
    teks = WORLD_XML.read_text()
    pola = re.compile(r'[ \t]*<key\s+name="home"[\s\S]*?/>')
    if not pola.search(teks):
        raise RuntimeError('<key name="home"> tidak ditemukan di world.xml')
    (BASE_DIR / "world.xml.bak").write_text(teks)
    WORLD_XML.write_text(pola.sub(lambda _: key_xml, teks, count=1))


def main():
    print("Mencari pose keyframe 'home' paling stabil (diuji diam, ayunan, noise RL, dan dorongan)...")
    cands = []
    # Fokus di basin pose 4 ujung jari dengan jempol sedikit digeser untuk margin CoM maksimal
    for f1_fl in [0.15, 0.25, 0.35]:
        for f2_fl in [0.15, 0.30]:
            for f3_fl in [0.25, 0.30, 0.35, 0.45]:
                for f_sp in [0.25, 0.35]:
                    for th_fl in [-0.70, -0.75]:
                        for th_ab in [0.0, 0.15, 0.25]:
                            ctrl = np.array([
                                f1_fl + f_sp, -f1_fl + f_sp,
                                f2_fl, -f2_fl,
                                f3_fl - f_sp, -f3_fl - f_sp,
                                th_fl + th_ab, -th_fl + th_ab,
                            ])
                            if float(np.max(np.abs(ctrl))) > 0.98:
                                continue
                            r = eval_ctrl(ctrl)
                            if r is not None:
                                cands.append(r)

    if not cands:
        raise RuntimeError("Tidak ada kandidat stabil ditemukan.")

    # Prioritas utama: KETAHANAN DINAMIS dulu, baru margin CoM & jumlah tip_pad
    cands.sort(
        key=lambda r: (
            r["survives_wave"] and r["survives_noise"] and r["survives_push"],
            r["survives_push"],
            r["survives_wave"],
            r["survives_noise"],
            r["margin"],
            len(r["tip_pads"]),
            -r["max_ctrl"],
        ),
        reverse=True,
    )

    print(f"\nDitemukan {len(cands)} pose statis 4-jari valid. Top 5 (diurutkan paling tahan goyangan):")
    for i, r in enumerate(cands[:5]):
        print(
            f"  [{i}] push={str(r['survives_push']):5s} wave={str(r['survives_wave']):5s}({r['min_up_wave']:.2f}) "
            f"noise={str(r['survives_noise']):5s}({r['min_up_noise']:.2f}) "
            f"margin={r['margin']*1000:5.1f}mm palm_z={r['palm_z']*100:5.2f}cm "
            f"imu_z={r['imu_up_z']:.3f} maxF={r['max_frc']:.3f}Nm maxC={r['max_ctrl']:.2f}"
        )
        print(f"      con={r['con_geoms']} ctrl={np.round(r['ctrl'], 2)}")

    best = cands[0]
    tulis_ke_world(best["qpos"], best["ctrl"])
    print("\nworld.xml berhasil diperbarui (backup: world.xml.bak).")

    # Verifikasi reload dari disk + tahan diam 10 detik penuh
    m2 = mujoco.MjModel.from_xml_path(str(WORLD_XML))
    d2 = mujoco.MjData(m2)
    kid = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(m2, d2, kid)
    for _ in range(5000):  # 10 detik
        mujoco.mj_step(m2, d2)
    mujoco.mj_forward(m2, d2)

    palm_p = d2.site_xpos[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_SITE, "palm")]
    imu_r = d2.site_xmat[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_SITE, "imu")].reshape(3, 3)
    con_final = sorted(get_floor_contacts(m2, d2))
    print("\n=== VERIFIKASI RELOAD + 10 DETIK DIAM ===")
    print(f"  palm pos : {np.round(palm_p, 4)} m")
    print(f"  imu_up.z : {imu_r[2, 2]:+.3f}")
    print(f"  max qvel : {np.max(np.abs(d2.qvel)):.6f}")
    print(f"  max frc  : {np.max(np.abs(d2.actuator_force)):.4f} N.m (limit 0.18)")
    print(f"  kontak   : {con_final}")
    if "palm_col" in con_final or imu_r[2, 2] < 0.85 or palm_p[2] < 0.085:
        print("  [PERINGATAN] Pose masih jatuh saat verifikasi reload!")
    else:
        print("  [OK] Pose stabil 10 detik tanpa jatuh & tanpa kontak telapak!")


if __name__ == "__main__":
    main()
