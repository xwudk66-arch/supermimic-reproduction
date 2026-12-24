import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

class MotionTrackingReward:
    def __init__(self, model: mujoco.MjModel, control_dt: float = 0.02)-> None:
        self.model = model
        self.ref_data = mujoco.MjData(self.model)
        self.control_dt = control_dt
        self.root_id = self.model.body("pelvis").id
        tracked_body_names = [
            "pelvis",
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_roll_link",
            "torso_link",
            "left_shoulder_roll_link",
            "left_elbow_link",
            "right_shoulder_roll_link",
            "right_elbow_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link"
        ]
        self.tracked_body_names = tracked_body_names
        self.len = len(tracked_body_names)
        self.tracked_body_ids = np.zeros(len(tracked_body_names), dtype = int)
        for i in range(len(tracked_body_names)):
            self.tracked_body_ids[i] = self.model.body(tracked_body_names[i]).id
        self.joint_lower = self.model.jnt_range[1:, 0]
        self.joint_upper = self.model.jnt_range[1:, 1]

    def update_reference(self, qpos: np.ndarray, qvel: np.ndarray)->None:
        self.ref_data.qpos[:] = qpos
        self.ref_data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.ref_data)
        return None

    def get_body_states(self, data: mujoco.MjData) ->dict[str, np.ndarray]:
        body_position = data.xpos[self.tracked_body_ids]
        body_rotation = data.xmat[self.tracked_body_ids].reshape(-1, 3, 3)
        output = {}
        output["pos"] = body_position
        output["rot"] = body_rotation
        angular_vel = []
        linear_vel = []
        res = np.zeros((6, ))
        for i in self.tracked_body_ids:
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_XBODY, i, res, 0)
            angular_vel.append(res[0:3].copy())
            linear_vel.append(res[3: ].copy())
        output["lin_vel"] = np.array(linear_vel)
        output["ang_vel"] = np.array(angular_vel)
        return output

    def compute_tracking_errors(self, act: dict[str, np.ndarray], ref: dict[str, np.ndarray]) ->dict[str, float]:
        body_position_error = (((ref["pos"] - act["pos"])**2).sum())/self.len
        body_linear_vel_error = (((ref["lin_vel"] - act["lin_vel"])**2).sum())/self.len
        body_ang_vel_error = (((ref["ang_vel"] - act["ang_vel"])**2).sum())/self.len

        R_diff = ref["rot"]@act["rot"].transpose(0, 2, 1)
        ang = Rotation.from_matrix(R_diff).magnitude()
        body_ori_error = ((ang**2).sum())/self.len

        root_position_error = (((ref["pos"][0] - act["pos"][0])**2).sum())
        R_diff = ref["rot"][0]@act["rot"][0].T
        ang = Rotation.from_matrix(R_diff).magnitude()
        root_ori_error = ((ang**2).sum())

        output = {"body_pos":body_position_error,
                  "body_rot":body_ori_error,
                  "body_lin_vel":body_linear_vel_error,
                  "body_ang_vel":body_ang_vel_error,
                  "root_pos":root_position_error,
                  "root_rot":root_ori_error}

        return output

    def compute_tracking_reward(self, errors: dict[str, float]) -> float:
        b_p_reward = float(np.exp(-errors["body_pos"]/(0.3)**2))
        b_o_reward = float(np.exp(-errors["body_rot"]/(0.4)**2))
        b_l_reward = float(np.exp(-errors["body_lin_vel"]/(1.0)**2))
        b_a_reward = float(np.exp(-errors["body_ang_vel"]/(3.14)**2))
        r_p_reward = float(np.exp(-errors["root_pos"]/(0.3)**2))
        r_o_reward = float(np.exp(-errors["root_rot"]/(0.4)**2))

        output = 1.0*b_p_reward + 1.0*b_o_reward + 1.0*b_l_reward +1.0*b_a_reward +0.5*r_p_reward + 0.5*r_o_reward
        return output

    def compute_penalty(self, qpos: np.ndarray, action: np.ndarray, previous_action: np.ndarray) -> float:
        P_smooth = ((action - previous_action)**2).sum()
        P_limit = (np.maximum(0, qpos[7:] - self.joint_upper) + np.maximum(0, self.joint_lower - qpos[7: ])).sum()
        return -0.1*P_smooth - 2*P_limit

    def compute_reward(self, data: mujoco.MjData, action: np.ndarray, previous_action: np.ndarray) -> float:
        act_states = self.get_body_states(data)
        ref_states = self.get_body_states(self.ref_data)
        errors = self.compute_tracking_errors(act_states, ref_states)
        r_tra = self.compute_tracking_reward(errors)
        p = self.compute_penalty(data.qpos, action, previous_action)
        return self.control_dt*(r_tra + p)

    def check_termination(self, data: mujoco.MjData) -> bool:
        ez = np.abs(data.xpos[self.root_id, 2] - self.ref_data.xpos[self.root_id, 2])
        if ez > 0.25:
            return True
        R = data.body("pelvis").xmat.reshape(3, 3)
        G_world = np.array([0, 0, -1])
        G_act = R.T@G_world.astype(float)
        R = self.ref_data.body("pelvis").xmat.reshape(3, 3)
        G_world = np.array([0, 0, -1])
        G_ref = R.T@G_world.astype(float)
        eti = np.abs(G_act[2] - G_ref[2])
        if eti > 0.8:
            return True
        return False

        






