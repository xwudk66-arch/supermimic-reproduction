import numpy as np
from sim import G1sim

class MotionTrackingEnv:
    def __init__(self, sim:G1sim, rng: np.random.Generator, history_length: int = 10, action_scale: float = 0.25) -> None:
        self.sim = sim
        self.rng = rng
        self.history_length = history_length
        self.default_qpos = self.sim.model.qpos0[7:].copy()
        self.action_scale = np.full((29, ), action_scale)
        self.previous_action = np.zeros((29, ))
        self.obs_history = np.zeros((self.history_length, 93))

    def get_projected_gravity(self) -> np.ndarray:
        R = self.sim.data.body("pelvis").xmat.reshape(3, 3)
        G_world = np.array([0, 0, -1])
        G_local = R.T@G_world.astype(float)
        return G_local

    def get_observation(self) -> np.ndarray:
        data = self.sim.data
        return np.concatenate((
            data.qpos[7:] - self.default_qpos,
            data.qvel[6:],
            data.qvel[3:6],
            self.get_projected_gravity(),
            self.previous_action,
        ))


    def reset_history(self, observation: np.ndarray) -> None:
        self.obs_history = np.repeat(observation[None, :], self.history_length, axis=0)
        return None

    def update_history(self, observation: np.ndarray) -> None:
        self.obs_history = np.roll(self.obs_history, -1, axis = 0)
        self.obs_history[-1] = observation
        return None

    def add_action_noise(self, action: np.ndarray, noise_std: float = 0.1) -> np.ndarray:
        return action + self.rng.normal(0.0, noise_std, (29, ))

    def action_to_control(self, action: np.ndarray) -> np.ndarray:
        return self.default_qpos + self.action_scale * action

    
