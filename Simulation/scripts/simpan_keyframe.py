"""Atur pose tangan di viewer MuJoCo lalu simpan sebagai keyframe "home".

Cara pakai (dari folder proyek, venv aktif):
    python scripts/simpan_keyframe.py

Atur slider di panel kanan (Control) pada jendela viewer, lalu ketik
perintah di TERMINAL ini (akhiri dengan Enter):
    p  -> pause / lanjutkan fisika
    s  -> simpan pose sekarang ke keyframe_tersimpan.txt (+ tampilkan)
    w  -> simpan DAN langsung ganti <key name="home"> di world.xml
    r  -> reset ke keyframe home yang ada di world.xml
    0  -> reset ke pose default (qpos0)
    i  -> info kontak & tinggi telapak saat ini
    q  -> keluar
"""

import pathlib
import re
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

BASE_DIR = pathlib.Path(__file__).parent.parent.resolve()
WORLD_XML = BASE_DIR / "world.xml"
OUT_TXT = BASE_DIR / "keyframe_tersimpan.txt"


def fmt(arr):
    return " ".join(f"{v:.7g}" for v in arr)


def buat_key_xml(data):
    return (
        '    <key name="home"\n'
        f'         qpos="{fmt(data.qpos)}"\n'
        f'         ctrl="{fmt(data.ctrl)}"/>'
    )


def tulis_ke_world(key_xml):
    teks = WORLD_XML.read_text()
    pola = re.compile(r'[ \t]*<key\s+name="home"[\s\S]*?/>')
    if not pola.search(teks):
        raise RuntimeError('<key name="home"> tidak ditemukan di world.xml')
    teks_baru = pola.sub(lambda _: key_xml, teks, count=1)
    (BASE_DIR / "world.xml.bak").write_text(teks)
    WORLD_XML.write_text(teks_baru)


def info(model, data):
    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "palm")
    imu = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    geoms = set()
    for c in range(data.ncon):
        con = data.contact[c]
        for g in (con.geom1, con.geom2):
            nama = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if nama != "lantai":
                geoms.add(nama)
    up_z = data.site_xmat[imu].reshape(3, 3)[2, 2]
    print(f"  palm_z = {data.site_xpos[palm][2]:.4f} m | imu_up.z = {up_z:+.3f}")
    print(f"  kontak ke lantai: {sorted(geoms)}")
    print(f"  palm menyentuh lantai: {'YA' if 'palm_col' in geoms else 'tidak'}")
    print(f"  ctrl = [{fmt(data.ctrl)}]")


def main():
    model = mujoco.MjModel.from_xml_path(str(WORLD_XML))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    state = {"paused": False, "quit": False, "cmd": None}

    def baca_terminal():
        while not state["quit"]:
            try:
                state["cmd"] = input("perintah [p/s/w/r/0/i/q] > ").strip().lower()
            except EOFError:
                state["cmd"] = "q"
            while state["cmd"] is not None and not state["quit"]:
                time.sleep(0.02)

    print(__doc__)
    threading.Thread(target=baca_terminal, daemon=True).start()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running() and not state["quit"]:
            mulai = time.time()
            cmd = state["cmd"]
            if cmd is not None:
                with viewer.lock():
                    if cmd == "p":
                        state["paused"] = not state["paused"]
                        print("  PAUSE" if state["paused"] else "  LANJUT")
                    elif cmd in ("s", "w"):
                        key_xml = buat_key_xml(data)
                        with OUT_TXT.open("a") as f:
                            f.write(f"<!-- {time.ctime()} -->\n{key_xml}\n\n")
                        print(key_xml)
                        print(f"  -> ditambahkan ke {OUT_TXT.name}")
                        if cmd == "w":
                            tulis_ke_world(key_xml)
                            print("  -> world.xml diperbarui (backup: world.xml.bak)")
                        info(model, data)
                    elif cmd == "r" and key_id >= 0:
                        mujoco.mj_resetDataKeyframe(model, data, key_id)
                        mujoco.mj_forward(model, data)
                        print("  reset ke keyframe home")
                    elif cmd == "0":
                        mujoco.mj_resetData(model, data)
                        mujoco.mj_forward(model, data)
                        print("  reset ke qpos0")
                    elif cmd == "i":
                        info(model, data)
                    elif cmd == "q":
                        state["quit"] = True
                    elif cmd:
                        print("  perintah tidak dikenal")
                state["cmd"] = None

            if not state["paused"]:
                with viewer.lock():
                    for _ in range(10):  # 10 x 2 ms = 20 ms (50 Hz)
                        mujoco.mj_step(model, data)
            viewer.sync()
            sisa = model.opt.timestep * 10 - (time.time() - mulai)
            if sisa > 0:
                time.sleep(sisa)
    state["quit"] = True


if __name__ == "__main__":
    main()
