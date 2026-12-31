"""B4: Deterministic World Model Architecture (GenCoordRepresentation + Dynamics)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_apply_inverse
from rsl_rl.modules import EmpiricalNormalization
from supermimic.representations import (
    PROPRIO_NOISE_HALF_WIDTHS,
    _assemble_goal,
    motion_anchor_window,
    motion_goal_window,
)
from supermimic.utils.helpers import quat_integrate

from actor import build_mlp

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.tracking.mdp.commands import MotionLoader
    from mjlab.utils.forward_kinematics import ForwardKinematics
    from supermimic.sim_context import SimContext


class GenCoordRepresentation(nn.Module):
    """Generalized-coordinate (joint-space) state representation and semi-implicit integrator.

    Full state (13 + 2N): [root_pos(3), root_quat(4), qj(N), root_lin_vel(3), root_ang_vel(3), vj(N)]
    Aux state  (7):       [root_pos(3), root_quat(4)]
    Rep state  (10 + 2N): [z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]
    Prediction (6 + N):   [dv_b(3), dw_b(3), dvj(N)] in current root body frame
    """

    LOSS_WEIGHT_CONFIG: dict[str, str] = {
        "root_pos": "nominal_error_root_pose_pos",
        "root_ori": "nominal_error_root_pose_ori",
        "joint_pos": "nominal_error_joint_pos",
        "joint_vel": "nominal_error_joint_vel",
    }

    actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state"
    substep_coeff: float = 1.0
    dt: float = 0.02

    def __init__(
        self,
        num_joints: int,
        default_joint_pos: torch.Tensor,
        *,
        dt: float = 0.02,
        decimation: int = 4,
        actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state",
        num_actions: int | None = None,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.full_state_dim = 13 + 2 * num_joints
        self.rep_state_dim = 10 + 2 * num_joints
        self.prediction_dim = 6 + num_joints
        self.register_buffer(
            "_default_joint_pos", default_joint_pos.clone(), persistent=False
        )
        self.dt = dt
        self.substep_coeff = (decimation + 1) / (2 * decimation)
        self.actor_obs_mode = actor_obs_mode
        self.fk: ForwardKinematics | None = None

        n_act = num_joints if num_actions is None else num_actions
        self.register_buffer(
            "_proprio_noise_bounds",
            self.proprio_noise_bounds(n_act, default_joint_pos.device),
            persistent=False,
        )

    def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
        """Bind differentiable forward kinematics from the simulator's motion loader."""
        del sim_context
        self.fk = env.command_manager.get_term("motion").motion.fk

    def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
        """Extract world-frame root pose ``[root_pos(3), root_quat(4)]``."""
        return full_state[..., :7]

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        """Convert full simulator state ``(..., 13+2N)`` to root-body rep state ``(..., 10+2N)``."""
        N = self.num_joints
        flat = full_state.reshape(-1, self.full_state_dim)
        root_pos = flat[:, 0:3]
        root_quat = flat[:, 3:7]
        qj = flat[:, 7 : 7 + N]
        root_lin_vel = flat[:, 7 + N : 10 + N]
        root_ang_vel = flat[:, 10 + N : 13 + N]
        vj = flat[:, 13 + N : 13 + 2 * N]

        z = root_pos[:, 2:3]
        world_down = torch.zeros_like(root_lin_vel)
        world_down[:, 2] = -1.0
        g_b = quat_apply_inverse(root_quat, world_down)
        v_b = quat_apply_inverse(root_quat, root_lin_vel)
        w_b = quat_apply_inverse(root_quat, root_ang_vel)

        rep = torch.cat([z, g_b, v_b, w_b, qj, vj], dim=-1)
        return rep.reshape(*full_state.shape[:-1], self.rep_state_dim)

    def apply_prediction(
        self,
        aux_state: torch.Tensor,
        curr_rep_state: torch.Tensor,
        prediction: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Semi-implicit integration of accel-level velocity deltas ``[dv_b, dw_b, dvj]``."""
        N = self.num_joints
        c = self.substep_coeff

        v_b = curr_rep_state[..., 4:7]
        w_b = curr_rep_state[..., 7:10]
        qj = curr_rep_state[..., 10 : 10 + N]
        vj = curr_rep_state[..., 10 + N : 10 + 2 * N]

        dv_b = prediction[..., 0:3]
        dw_b = prediction[..., 3:6]
        dvj = prediction[..., 6 : 6 + N]

        next_v_cur = v_b + dv_b
        next_w_cur = w_b + dw_b
        next_vj = vj + dvj
        next_qj = qj + (vj + c * dvj) * dt

        root_pos = aux_state[..., :3]
        root_quat = aux_state[..., 3:7]
        v_global = quat_apply(root_quat, next_v_cur)
        w_global = quat_apply(root_quat, next_w_cur)
        v_pose = quat_apply(root_quat, v_b + c * dv_b)
        w_pose = quat_apply(root_quat, w_b + c * dw_b)

        next_root_pos = root_pos + v_pose * dt
        next_root_quat = quat_integrate(root_quat, w_pose, dt)

        next_v_b = quat_apply_inverse(next_root_quat, v_global)
        next_w_b = quat_apply_inverse(next_root_quat, w_global)
        world_down = torch.zeros_like(v_global)
        world_down[..., 2] = -1.0
        next_g_b = quat_apply_inverse(next_root_quat, world_down)

        next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
        next_rep = torch.cat(
            [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
            dim=-1,
        )
        return next_aux, next_rep

    def reconstruct_full_state(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> torch.Tensor:
        """Reconstruct world-frame full state ``(..., 13+2N)`` from ``(aux_state, rep_state)``."""
        N = self.num_joints
        z = rep_state[..., 0:1]
        v_b = rep_state[..., 4:7]
        w_b = rep_state[..., 7:10]
        qj = rep_state[..., 10 : 10 + N]
        vj = rep_state[..., 10 + N : 10 + 2 * N]

        root_pos = torch.cat([aux_state[..., :2], z], dim=-1)
        root_quat = aux_state[..., 3:7]
        v_global = quat_apply(root_quat, v_b)
        w_global = quat_apply(root_quat, w_b)
        return torch.cat([root_pos, root_quat, qj, v_global, w_global, vj], dim=-1)

    def loss_blocks(
        self, rep_state: torch.Tensor, aux_state: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return named squared-error blocks: root_pos, root_ori, joint_pos, joint_vel."""
        N = self.num_joints
        rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
        return {
            "root_pos": aux_state[..., :3],
            "root_ori": rot * math.sqrt(0.5),
            "joint_pos": rep_state[..., 10 : 10 + N],
            "joint_vel": rep_state[..., 10 + N : 10 + 2 * N],
        }

    def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
        """Extract ``[qj, vj]`` of shape ``(..., 2N)`` from ``rep_state``."""
        return rep_state[..., 10:]

    def proprio_term_widths(self, num_actions: int) -> list[int]:
        return [3, 3, self.num_joints, self.num_joints, num_actions]

    def proprio_obs_dim(self, num_actions: int) -> int:
        return sum(self.proprio_term_widths(num_actions))

    def proprio_noise_bounds(
        self, num_actions: int, device: torch.device | str
    ) -> torch.Tensor:
        widths = self.proprio_term_widths(num_actions)
        halves = PROPRIO_NOISE_HALF_WIDTHS.values()
        return torch.cat(
            [
                torch.full((w,), h, device=device)
                for w, h in zip(widths, halves, strict=True)
            ]
        )

    def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
        return obs + ((torch.rand_like(obs) * 2 - 1) * self._proprio_noise_bounds).detach()

    def compute_wm_obs(
        self,
        rep_state: torch.Tensor,
        joint_state: torch.Tensor,
        last_action: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Analytic noise-free proprio observation ``[g_b(3), w_b(3), qj-q0(N), vj(N), last_action(A)]``."""
        del sim_ctx
        g_b = rep_state[..., 1:4]
        w_b = rep_state[..., 7:10]
        qj, vj = joint_state.chunk(2, dim=-1)
        return torch.cat(
            [g_b, w_b, qj - self._default_joint_pos, vj, last_action], dim=-1
        )

    def compute_actor_sensor(
        self, rep_state: torch.Tensor, proprio: torch.Tensor, noisy: bool = False
    ) -> torch.Tensor:
        if self.actor_obs_mode == "rep_state":
            return torch.cat([rep_state, proprio[..., self.proprio_obs_dim(0) :]], dim=-1)
        return self.add_proprio_noise(proprio) if noisy else proprio

    def synth_actor_sensor(
        self,
        rep_state: torch.Tensor,
        joint_state: torch.Tensor,
        last_action: torch.Tensor,
        sim_ctx: torch.Tensor,
        noisy: bool = False,
    ) -> torch.Tensor:
        if self.actor_obs_mode == "rep_state":
            return torch.cat([rep_state, last_action], dim=-1)
        proprio = self.compute_wm_obs(rep_state, joint_state, last_action, sim_ctx)
        return self.compute_actor_sensor(rep_state, proprio, noisy)

    def compute_goal(
        self,
        motion: MotionLoader,
        motion_times: torch.Tensor,
        aux_state: torch.Tensor,
        origin: Literal["robot", "reference"],
    ) -> torch.Tensor:
        pos, quat = motion_anchor_window(motion, motion_times)
        joints = motion_goal_window(motion, motion_times)
        return _assemble_goal(joints, pos, quat, aux_state, origin)

    def world_frame_bodies(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.fk is not None, "Call representation.bind(env, sim_ctx) first"
        N = self.num_joints
        v_b = rep_state[..., 4:7]
        w_b = rep_state[..., 7:10]
        qj = rep_state[..., 10 : 10 + N]
        vj = rep_state[..., 10 + N : 10 + 2 * N]
        root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
        pos, quat, lin_vel, ang_vel = self.fk(
            root_pos,
            root_quat,
            qj,
            quat_apply(root_quat, v_b),
            quat_apply(root_quat, w_b),
            vj,
        )
        return pos, matrix_from_quat(quat), lin_vel, ang_vel


class Dynamics(nn.Module):
    """Deterministic differentiable forward model: ``(rep_state, action, aux_state, sim_ctx) -> (next_aux, next_rep)``."""

    def __init__(
        self,
        representation: GenCoordRepresentation,
        num_actions: int,
        sim_ctx_dim: int,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        hidden_dims: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.num_rep_state = representation.rep_state_dim
        self.num_actions = num_actions
        self.dt = representation.dt
        self._apply_prediction = representation.apply_prediction

        self.register_buffer("action_scale", action_scale.clone())
        self.register_buffer("action_offset", action_offset.clone())

        self.state_normalizer = EmpiricalNormalization(self.num_rep_state)
        self.action_normalizer = EmpiricalNormalization(num_actions)

        self.mlp = build_mlp(
            self.num_rep_state + num_actions + sim_ctx_dim,
            hidden_dims,
            output_dim=representation.prediction_dim,
        )

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw normalized policy output to joint setpoint: ``action * action_scale + action_offset``."""
        return action * self.action_scale + self.action_offset

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict velocity deltas with normalized MLP and integrate into ``(next_aux, next_rep)``."""
        state_norm = self.state_normalizer(rep_state)
        action_norm = self.action_normalizer(self.proc(action))
        x = torch.cat([state_norm, action_norm, sim_ctx], dim=-1)
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            prediction = self.mlp(x).float()
        return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

    def normalizers(self) -> list[EmpiricalNormalization]:
        """Return ``[self.state_normalizer, self.action_normalizer]``."""
        return [self.state_normalizer, self.action_normalizer]
