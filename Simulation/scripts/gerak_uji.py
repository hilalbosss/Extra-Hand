import pathlib
import time

import mujoco
import mujoco.viewer
import numpy as np

BASE_DIR = pathlib.Path(__file__).parent.parent.resolve()

model = mujoco.MjModel.from_xml_path(str(BASE_DIR / "world.xml"))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    for aktuator in range(model.nu):
        for t in np.linspace(0, 2 * np.pi, 400):
            data.ctrl[:] = 0.0
            data.ctrl[aktuator] = 0.5 * np.sin(t)
            for _ in range(5):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.005)
