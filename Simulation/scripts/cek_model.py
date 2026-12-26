import pathlib

import mujoco
import numpy as np

BASE_DIR = pathlib.Path(__file__).parent.parent.resolve()

model = mujoco.MjModel.from_xml_path(str(BASE_DIR / "world.xml"))
data = mujoco.MjData(model)

print("Jumlah joint :", model.njnt)
print("Jumlah aktuator:", model.nu)
print("Jumlah body   :", model.nbody)

print("\nDaftar aktuator:")
for i in range(model.nu):
    print(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))

# Cek ketidakstabilan dasar: simulasikan 2 detik tanpa perintah
for _ in range(1000):
    mujoco.mj_step(model, data)

print("\nPosisi joint setelah 2 detik:", np.round(data.qpos[:model.njnt], 3))
