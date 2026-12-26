"""Verifikasi & benchmark MuJoCo MJX pada world.xml:
1. Cek device JAX (GPU / CPU) & pemuatan mjx.put_model (20 equality constraints, kontak, 30 sensor).
2. Bandingkan akurasi fisika MJX vs MuJoCo CPU pada pose 'home' (diam 2 detik + gerak ayunan 1 detik).
3. Tuning solver (Newton / CG), iterations, dan ls_iterations sambil mengukur error 20 equality
   constraints, kontak lantai, waktu JIT compile, dan kecepatan step paralel (jax.vmap).
4. Uji scaling jumlah environment paralel (mis. 256 / 512 / 1024 / 2048 di GPU).

Cara pakai (setelah install jax & mujoco-mjx):
    python scripts/uji_mjx.py
    python scripts/uji_mjx.py --cpu
    python scripts/uji_mjx.py --batch 1024 --steps 200
    python scripts/uji_mjx.py --only-verify
"""

import argparse
import os
import pathlib
import sys
import time

if "--cpu" in sys.argv:
    os.environ["JAX_PLATFORMS"] = "cpu"

try:
    import jax
    jax.default_backend()
except Exception as _jax_err:
    if os.environ.get("JAX_PLATFORMS") != "cpu" and os.environ.get("_UJI_MJX_CPU_RETRY") != "1":
        print(f"[INFO] Inisialisasi JAX default gagal ({type(_jax_err).__name__}), beralih ke mode CPU (JAX_PLATFORMS=cpu)...")
        env = dict(os.environ)
        env["JAX_PLATFORMS"] = "cpu"
        env["_UJI_MJX_CPU_RETRY"] = "1"
        os.execvpe(sys.executable, [sys.executable, *sys.argv], env)
    raise

import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

BASE_DIR = pathlib.Path(__file__).parent.parent.resolve()
WORLD_XML = BASE_DIR / "world.xml"

SOLVER_NAMES = {
    int(mujoco.mjtSolver.mjSOL_NEWTON): "Newton",
    int(mujoco.mjtSolver.mjSOL_CG): "CG",
}


def load_home_model(solver=None, iterations=None, ls_iterations=None):
    m = mujoco.MjModel.from_xml_path(str(WORLD_XML))
    if solver is not None:
        m.opt.solver = int(solver)
    if iterations is not None:
        m.opt.iterations = int(iterations)
    if ls_iterations is not None:
        m.opt.ls_iterations = int(ls_iterations)

    d = mujoco.MjData(m)
    key_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id < 0:
        raise RuntimeError('Keyframe "home" tidak ditemukan di world.xml')
    mujoco.mj_resetDataKeyframe(m, d, key_id)
    mujoco.mj_forward(m, d)
    return m, d, key_id


def max_equality_error_mm(m, site_xpos):
    """Error maksimum jarak site1 <-> site2 pada seluruh 20 equality <connect> (dalam mm)."""
    site_xpos = np.asarray(site_xpos)
    max_err = 0.0
    for e in range(m.neq):
        s1 = int(m.eq_obj1id[e])
        s2 = int(m.eq_obj2id[e])
        err = float(np.linalg.norm(site_xpos[s1] - site_xpos[s2]))
        if err > max_err:
            max_err = err
    return max_err * 1000.0


def summarize_contacts(m, cpu_data):
    """Ringkasan kontak lantai dari MjData (baik CPU maupun hasil mjx.get_data)."""
    geoms = set()
    min_dist_mm = 0.0
    active = 0
    for c in range(cpu_data.ncon):
        con = cpu_data.contact[c]
        if con.geom1 < 0 or con.geom2 < 0:
            continue
        if con.dist <= 1e-4:
            active += 1
            min_dist_mm = min(min_dist_mm, float(con.dist) * 1000.0)
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
            if g1 is None or g2 is None:
                continue
            geoms.add(g2 if g1 == "lantai" else g1)
    palm_hit = "palm_col" in geoms
    fingers = sum(
        1
        for f in ("index", "middle", "ring", "thumb")
        if (f"{f}_tip_pad" in geoms or f"{f}_distal_col" in geoms)
    )
    return {
        "ncon": active,
        "palm_hit": palm_hit,
        "fingers": fingers,
        "geoms": sorted(geoms),
        "min_dist_mm": min_dist_mm,
    }


def make_wave_ctrls(base_ctrl, n_steps, dt, amp=0.10, freq=2.0):
    """Sinyal ayunan ringan bergantian (index+ring vs middle+thumb) untuk uji linkage saat gerak."""
    t = np.arange(n_steps, dtype=np.float32) * dt
    w = amp * np.sin(2.0 * np.pi * freq * t)
    ctrls = np.repeat(base_ctrl[None, :].astype(np.float32), n_steps, axis=0)
    ctrls[:, 0] += w
    ctrls[:, 1] -= w
    ctrls[:, 4] += w
    ctrls[:, 5] -= w
    ctrls[:, 2] -= w
    ctrls[:, 3] += w
    ctrls[:, 6] -= w
    ctrls[:, 7] += w
    return np.clip(ctrls, -1.57, 1.57)


def inspect_mjx_state(m, mjx_d, palm_id, imu_id):
    qpos = np.asarray(mjx_d.qpos)
    qvel = np.asarray(mjx_d.qvel)
    has_nan = bool(np.any(np.isnan(qpos)) or np.any(np.isnan(qvel)))
    if has_nan:
        return {"nan": True}

    site_xpos = np.asarray(mjx_d.site_xpos)
    site_xmat = np.asarray(mjx_d.site_xmat)
    palm_pos = site_xpos[palm_id]
    imu_up_z = float(site_xmat[imu_id].reshape(3, 3)[2, 2])
    eq_mm = max_equality_error_mm(m, site_xpos)

    cpu_d = mjx.get_data(m, mjx_d)
    con = summarize_contacts(m, cpu_d)
    max_frc = float(np.max(np.abs(cpu_d.actuator_force)))

    return {
        "nan": False,
        "palm_pos": palm_pos,
        "palm_z_cm": float(palm_pos[2]) * 100.0,
        "imu_up_z": imu_up_z,
        "eq_mm": eq_mm,
        "max_qvel": float(np.max(np.abs(qvel))),
        "max_frc": max_frc,
        "con": con,
        "sensordata": np.asarray(mjx_d.sensordata),
    }


def inspect_cpu_state(m, d, palm_id, imu_id):
    has_nan = bool(np.any(np.isnan(d.qpos)) or np.any(np.isnan(d.qvel)))
    if has_nan:
        return {"nan": True}
    palm_pos = d.site_xpos[palm_id].copy()
    imu_up_z = float(d.site_xmat[imu_id].reshape(3, 3)[2, 2])
    eq_mm = max_equality_error_mm(m, d.site_xpos)
    con = summarize_contacts(m, d)
    return {
        "nan": False,
        "palm_pos": palm_pos,
        "palm_z_cm": float(palm_pos[2]) * 100.0,
        "imu_up_z": imu_up_z,
        "eq_mm": eq_mm,
        "max_qvel": float(np.max(np.abs(d.qvel))),
        "max_frc": float(np.max(np.abs(d.actuator_force))),
        "con": con,
        "sensordata": d.sensordata.copy(),
    }


def run_mjx_rollout_single(mjx_model, mjx_d0, n_steps, ctrls_jnp=None):
    if ctrls_jnp is None:

        @jax.jit
        def _rollout_const(d0):
            def body(d, _):
                return mjx.step(mjx_model, d), None

            d_end, _ = jax.lax.scan(body, d0, None, length=n_steps)
            return d_end

        d_end = _rollout_const(mjx_d0)
    else:

        @jax.jit
        def _rollout_ctrl(d0, ctrls):
            def body(d, u):
                d = d.replace(ctrl=u)
                return mjx.step(mjx_model, d), None

            d_end, _ = jax.lax.scan(body, d0, ctrls)
            return d_end

        d_end = _rollout_ctrl(mjx_d0, ctrls_jnp)

    jax.block_until_ready(d_end.qpos)
    return d_end


def make_batch_data(mjx_d0, batch_size):
    return jax.tree_util.tree_map(
        lambda x: jnp.repeat(jnp.asarray(x)[None, ...], batch_size, axis=0),
        mjx_d0,
    )


def make_batch_ctrls(base_ctrl, n_steps, dt, batch_size, amp=0.10, freq=2.0):
    """Susun ctrl paralel: env 0 statis (home), env 1 ayunan 2 Hz, sisanya selang-seling."""
    c_stat = np.repeat(base_ctrl[None, :].astype(np.float32), n_steps, axis=0)
    c_wave = make_wave_ctrls(base_ctrl, n_steps, dt, amp=amp, freq=freq)
    ctrls = np.repeat(c_stat[:, None, :], batch_size, axis=1)
    for b in range(1, batch_size, 2):
        ctrls[:, b, :] = c_wave
    return jnp.asarray(ctrls)


def benchmark_parallel(mjx_model, mjx_d0, batch_size, n_steps, ctrls_jnp=None, n_runs=2):
    """Ukur waktu JIT compile + throughput paralel (physics steps/s dan RL 50 Hz steps/s)."""
    d_batch = make_batch_data(mjx_d0, batch_size)
    jax.block_until_ready(d_batch.qpos)

    step_vmap = jax.vmap(mjx.step, in_axes=(None, 0))

    if ctrls_jnp is None:

        @jax.jit
        def rollout_batch(d0):
            def body(d, _):
                return step_vmap(mjx_model, d), None

            d_end, _ = jax.lax.scan(body, d0, None, length=n_steps)
            return d_end

        t0 = time.perf_counter()
        d_out = rollout_batch(d_batch)
        jax.block_until_ready(d_out.qpos)
        compile_s = time.perf_counter() - t0

        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            d_out = rollout_batch(d_batch)
            jax.block_until_ready(d_out.qpos)
            times.append(time.perf_counter() - t0)
    else:

        @jax.jit
        def rollout_batch_ctrl(d0, u_seq):
            def body(d, u):
                return step_vmap(mjx_model, d.replace(ctrl=u)), None

            d_end, _ = jax.lax.scan(body, d0, u_seq)
            return d_end

        t0 = time.perf_counter()
        d_out = rollout_batch_ctrl(d_batch, ctrls_jnp)
        jax.block_until_ready(d_out.qpos)
        compile_s = time.perf_counter() - t0

        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            d_out = rollout_batch_ctrl(d_batch, ctrls_jnp)
            jax.block_until_ready(d_out.qpos)
            times.append(time.perf_counter() - t0)

    avg_s = float(np.mean(times))
    total_phys_steps = batch_size * n_steps
    phys_sps = total_phys_steps / avg_s
    rl_sps = phys_sps / 10.0  # 50 Hz RL = 10 physics steps @ 0.002s
    has_nan = bool(jnp.any(jnp.isnan(d_out.qpos)) or jnp.any(jnp.isnan(d_out.qvel)))
    return {
        "compile_s": compile_s,
        "avg_s": avg_s,
        "phys_sps": phys_sps,
        "rl_sps": rl_sps,
        "nan": has_nan,
        "d_out": d_out,
    }


def main():
    parser = argparse.ArgumentParser(description="Uji kompatibilitas & tuning MJX pada world.xml")
    parser.add_argument("--cpu", action="store_true", help="Paksa backend JAX CPU (aman untuk laptop tanpa GPU)")
    parser.add_argument("--batch", type=int, default=None, help="Jumlah env paralel untuk tabel tuning")
    parser.add_argument("--steps", type=int, default=None, help="Jumlah physics steps per benchmark run")
    parser.add_argument("--only-verify", action="store_true", help="Hanya jalankan verifikasi CPU vs MJX")
    parser.add_argument("--skip-scaling", action="store_true", help="Lewati uji scaling ukuran batch di bagian akhir")
    args = parser.parse_args()

    backend = jax.default_backend()
    devices = jax.devices()
    mjx_impl = "jax" if backend == "cpu" else None
    print("=" * 78)
    print("1. INFO ENVIRONMENT & DEVICE")
    print("=" * 78)
    print(f"  MuJoCo version : {mujoco.__version__}")
    print(f"  JAX version    : {jax.__version__}")
    print(f"  JAX backend    : {backend}")
    print(f"  JAX devices    : {devices}")
    if backend == "cpu":
        print("  [INFO] JAX berjalan di CPU (impl='jax'). Pesan 'Failed to import warp' di atas")
        print("         normal jika tidak ada GPU. Benchmark paralel memakai batch kecil di CPU;")
        print("         untuk training 1024-2048 env penuh, jalankan skrip/training di GPU Kaggle/TPU.")

    # Default batch & steps menyesuaikan GPU vs CPU
    bench_batch = args.batch if args.batch is not None else (1024 if backend != "cpu" else 8)
    bench_steps = args.steps if args.steps is not None else (200 if backend != "cpu" else 500)

    # ------------------------------------------------------------------
    # 2. UJI PEMUATAN MODEL & SENSOR DI MJX
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("2. UJI PEMUATAN world.xml KE MJX (20 EQUALITY, KONTAK, 30 SENSOR)")
    print("=" * 78)
    m, d_cpu, _ = load_home_model()
    palm_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "palm")
    imu_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "imu")

    print(
        f"  Model: nq={m.nq}, nv={m.nv}, nu={m.nu}, neq={m.neq}, "
        f"nsensor={m.nsensor}, dt={m.opt.timestep}, "
        f"solver={SOLVER_NAMES.get(int(m.opt.solver), m.opt.solver)} "
        f"({m.opt.iterations}, {m.opt.ls_iterations})"
    )
    try:
        mjx_model = mjx.put_model(m, impl=mjx_impl)
        mjx_d0 = mjx.put_data(m, d_cpu, impl=mjx_impl)
        mjx_d0 = jax.jit(mjx.forward)(mjx_model, mjx_d0)
        jax.block_until_ready(mjx_d0.qpos)
        print("  [OK] mjx.put_model & mjx.forward berhasil tanpa error!")
    except Exception as e:
        print(f"  [GAGAL] mjx.put_model / mjx.forward error: {type(e).__name__}: {e}")
        return

    # Cek kesamaan 30 sensor pada t=0
    cpu_sens = d_cpu.sensordata.copy()
    mjx_sens = np.asarray(mjx_d0.sensordata)
    sens_diff = float(np.max(np.abs(cpu_sens - mjx_sens)))
    print(f"  Selisih maksimum 30 sensor CPU vs MJX (t=0): {sens_diff:.6f}")

    # ------------------------------------------------------------------
    # 3. VERIFIKASI FISIKA: MUJOCO CPU vs MJX (DIAM 2s + GERAK 1s)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("3. VERIFIKASI FISIKA: MUJOCO CPU vs MJX (SETTING XML SAAT INI)")
    print("=" * 78)

    # 3a. Diam 2 detik (1000 step)
    m_cpu, d_stat_cpu, _ = load_home_model()
    for _ in range(1000):
        mujoco.mj_step(m_cpu, d_stat_cpu)
    mujoco.mj_forward(m_cpu, d_stat_cpu)
    st_cpu = inspect_cpu_state(m_cpu, d_stat_cpu, palm_id, imu_id)

    d_stat_mjx = run_mjx_rollout_single(mjx_model, mjx_d0, n_steps=1000)
    st_mjx = inspect_mjx_state(m, d_stat_mjx, palm_id, imu_id)

    print("  [A] Berdiri diam 2.0 detik (1000 step):")
    for lbl, st in (("MuJoCo CPU", st_cpu), ("MuJoCo MJX", st_mjx)):
        if st["nan"]:
            print(f"      {lbl:10s}: [NaN!]")
        else:
            c = st["con"]
            print(
                f"      {lbl:10s}: palm_z={st['palm_z_cm']:5.2f}cm | imu_up.z={st['imu_up_z']:+.3f} | "
                f"eq_err={st['eq_mm']:.3f}mm | maxF={st['max_frc']:.3f}Nm | "
                f"ncon={c['ncon']} jari={c['fingers']}/4 palm_hit={c['palm_hit']}"
            )
            print(f"                  kontak={c['geoms']} (min_dist={c['min_dist_mm']:.3f}mm)")

    # 3b. Gerak ayunan 1 detik (500 step)
    base_ctrl = d_cpu.ctrl.copy()
    ctrls_wave = make_wave_ctrls(base_ctrl, n_steps=500, dt=m.opt.timestep, amp=0.10, freq=2.0)

    m_cpu2, d_mov_cpu, _ = load_home_model()
    for u in ctrls_wave:
        d_mov_cpu.ctrl[:] = u
        mujoco.mj_step(m_cpu2, d_mov_cpu)
    mujoco.mj_forward(m_cpu2, d_mov_cpu)
    mv_cpu = inspect_cpu_state(m_cpu2, d_mov_cpu, palm_id, imu_id)

    d_mov_mjx = run_mjx_rollout_single(mjx_model, mjx_d0, n_steps=500, ctrls_jnp=jnp.asarray(ctrls_wave))
    mv_mjx = inspect_mjx_state(m, d_mov_mjx, palm_id, imu_id)

    print("\n  [B] Gerak ayunan jari +-0.10 rad @ 2 Hz selama 1.0 detik (500 step):")
    for lbl, st in (("MuJoCo CPU", mv_cpu), ("MuJoCo MJX", mv_mjx)):
        if st["nan"]:
            print(f"      {lbl:10s}: [NaN!]")
        else:
            c = st["con"]
            print(
                f"      {lbl:10s}: palm_z={st['palm_z_cm']:5.2f}cm | imu_up.z={st['imu_up_z']:+.3f} | "
                f"eq_err={st['eq_mm']:.3f}mm | maxF={st['max_frc']:.3f}Nm | "
                f"palm_hit={c['palm_hit']}"
            )

    if args.only_verify:
        return

    # ------------------------------------------------------------------
    # 4. TUNING SOLVER, ITERATIONS, LS_ITERATIONS + BENCHMARK PARALEL
    # ------------------------------------------------------------------
    dur_s = bench_steps * m.opt.timestep
    print("\n" + "=" * 78)
    print(f"4. TUNING ITERATIONS & BENCHMARK PARALEL (batch={bench_batch}, steps={bench_steps} = {dur_s:.2f}s)")
    print("=" * 78)
    configs = [
        (mujoco.mjtSolver.mjSOL_NEWTON, 50, 20),  # setting world.xml saat ini
        (mujoco.mjtSolver.mjSOL_NEWTON, 20, 10),
        (mujoco.mjtSolver.mjSOL_NEWTON, 10, 8),
        (mujoco.mjtSolver.mjSOL_NEWTON, 6, 6),
        (mujoco.mjtSolver.mjSOL_NEWTON, 4, 4),
        (mujoco.mjtSolver.mjSOL_CG, 20, 10),
        (mujoco.mjtSolver.mjSOL_CG, 10, 6),
    ]

    header = (
        f"  {'Setting':16s} | {'Status':7s} | {'palm_z':6s} | {'imu_z':6s} | "
        f"{'eq_diam':8s} | {'eq_gerak':8s} | {'JIT(s)':6s} | {'phys/s':10s} | {'RL50Hz/s':9s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    ctrls_batch = make_batch_ctrls(base_ctrl, bench_steps, m.opt.timestep, bench_batch, amp=0.10, freq=2.0)

    valid_results = []
    for solver, iters, ls_iters in configs:
        label = f"{SOLVER_NAMES[int(solver)]}({iters},{ls_iters})"
        try:
            mc, dc, _ = load_home_model(solver=solver, iterations=iters, ls_iterations=ls_iters)
            mm = mjx.put_model(mc, impl=mjx_impl)
            md0 = mjx.put_data(mc, dc, impl=mjx_impl)

            bench = benchmark_parallel(mm, md0, batch_size=bench_batch, n_steps=bench_steps, ctrls_jnp=ctrls_batch)
            d_stat = jax.tree_util.tree_map(lambda x: x[0], bench["d_out"])
            d_wave = jax.tree_util.tree_map(lambda x: x[min(1, bench_batch - 1)], bench["d_out"])
            res_s = inspect_mjx_state(mc, d_stat, palm_id, imu_id)
            res_m = inspect_mjx_state(mc, d_wave, palm_id, imu_id)

            if res_s["nan"] or res_m["nan"] or bench["nan"]:
                print(f"  {label:16s} | {'NaN':7s} | {'-':6s} | {'-':6s} | {'-':8s} | {'-':8s} | {bench['compile_s']:6.2f} | {'-':10s} | {'-':9s}")
                continue

            ok = (
                (not res_s["con"]["palm_hit"])
                and (not res_m["con"]["palm_hit"])
                and res_s["imu_up_z"] >= 0.85
                and res_m["imu_up_z"] >= 0.85
                and res_s["eq_mm"] < 1.0
                and res_m["eq_mm"] < 2.5
            )
            status = "OK" if ok else "LONGGAR"
            print(
                f"  {label:16s} | {status:7s} | {res_s['palm_z_cm']:5.2f}c | {res_s['imu_up_z']:+6.3f} | "
                f"{res_s['eq_mm']:6.3f}mm | {res_m['eq_mm']:6.3f}mm | {bench['compile_s']:6.2f} | "
                f"{bench['phys_sps']:10,.0f} | {bench['rl_sps']:9,.0f}"
            )
            if ok:
                valid_results.append((bench["rl_sps"], solver, iters, ls_iters, res_s, res_m, bench))
        except Exception as e:
            print(f"  {label:16s} | ERR     | {type(e).__name__}: {e}")

    if not valid_results:
        print("\n  [PERINGATAN] Belum ada setting yang lulus semua kriteria ketat (eq_diam<1mm, eq_gerak<2.5mm).")
        return

    valid_results.sort(key=lambda x: x[0], reverse=True)
    best_rl_sps, best_solver, best_it, best_ls, best_s, best_m, _ = valid_results[0]
    best_name = SOLVER_NAMES[int(best_solver)]
    min_per_1m = (1_000_000.0 / best_rl_sps) / 60.0

    print("\n  REKOMENDASI TERBAIK (Lulus akurasi 20 equality + tercepat):")
    print(
        f'    <option timestep="0.002" integrator="implicitfast" '
        f'solver="{best_name}" iterations="{best_it}" ls_iterations="{best_ls}" cone="pyramidal"/>'
    )
    print(
        f"    eq_diam={best_s['eq_mm']:.3f}mm, eq_gerak={best_m['eq_mm']:.3f}mm, "
        f"kecepatan={best_rl_sps:,.0f} RL-steps/s (~{min_per_1m:.1f} menit per 1 juta RL-steps @ batch={bench_batch})"
    )

    if args.skip_scaling:
        return

    # ------------------------------------------------------------------
    # 5. SCALING BATCH PARALEL UNTUK SETTING TERBAIK
    # ------------------------------------------------------------------
    scale_batches = [256, 512, 1024, 2048] if backend != "cpu" else [4, 8, 16, 32]
    scale_steps = min(bench_steps, 200)
    print("\n" + "=" * 78)
    print(f"5. SCALING BATCH PARALEL ({best_name}({best_it},{best_ls}), steps={scale_steps})")
    print("=" * 78)
    mc, dc, _ = load_home_model(solver=best_solver, iterations=best_it, ls_iterations=best_ls)
    mm = mjx.put_model(mc, impl=mjx_impl)
    md0 = mjx.put_data(mc, dc, impl=mjx_impl)

    for b in scale_batches:
        try:
            u_b = make_batch_ctrls(base_ctrl, scale_steps, mc.opt.timestep, b, amp=0.10, freq=2.0)
            res = benchmark_parallel(mm, md0, batch_size=b, n_steps=scale_steps, ctrls_jnp=u_b, n_runs=2)
            min_1m = (1_000_000.0 / res["rl_sps"]) / 60.0
            print(
                f"  batch={b:4d} | JIT={res['compile_s']:5.2f}s | "
                f"phys={res['phys_sps']:10,.0f}/s | RL50Hz={res['rl_sps']:8,.0f}/s | "
                f"1M RL steps ~ {min_1m:5.1f} menit | nan={res['nan']}"
            )
        except Exception as e:
            print(f"  batch={b:4d} | [SKIP/OOM] {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
