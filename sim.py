import mujoco
import numpy as np
from pathlib import Path

class G1sim:
    def __init__(self, xml_path: Path, control_dt: float = 0.02):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.control_dt = control_dt
        self.physics_dt = self.model.opt.timestep
        self.decimation = round(self.control_dt/self.physics_dt)
        if self.control_dt<=0:
            raise ValueError("Control_dt should be greater than 0")
        if self.decimation<1:
            raise ValueError("Decimation should be greater or equal to 1")
        mujoco.mj_forward(self.model, self.data)

    def compute_velocity(self, qpos_0: np.ndarray, qpos_1: np.ndarray, dt: float) -> np.ndarray:
        qvel = np.zeros((35, ), dtype=float)
        mujoco.mj_differentiatePos(self.model, qvel, dt, qpos_0, qpos_1)
        return qvel

    def get_state(self) -> dict[str, np.ndarray | float]:
        state = {"qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy(), "time": float(self.data.time)}
        return state

    def reset(self, qpos: np.ndarray, qvel: np.ndarray) -> dict[str, np.ndarray | float]:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.ctrl[:] = qpos[7:]
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def step(self, target_pos: np.ndarray) -> dict[str, np.ndarray | float]:
        self.data.ctrl[:] = target_pos
        mujoco.mj_step(self.model, self.data, nstep=self.decimation)
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()


            