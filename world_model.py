"""B4 learner workspace: Deterministic World Model Architecture (GenCoord + Dynamics)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_apply_inverse
from rsl_rl.modules import EmpiricalNormalization
from supermimic.utils.helpers import quat_integrate

from actor import build_mlp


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

    substep_coeff: float = 1.0
    dt: float = 0.02

    def __init__(self, num_joints: int, default_joint_pos: torch.Tensor) -> None:
        super().__init__()
        raise NotImplementedError

    def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
        """Extract world-frame root pose ``[root_pos(3), root_quat(4)]``."""
        raise NotImplementedError

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        """Convert full simulator state ``(..., 13+2N)`` to root-body rep state ``(..., 10+2N)``."""
        raise NotImplementedError

    def apply_prediction(
        self,
        aux_state: torch.Tensor,
        curr_rep_state: torch.Tensor,
        prediction: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Semi-implicit integration of accel-level velocity deltas ``[dv_b, dw_b, dvj]``."""
        raise NotImplementedError

    def reconstruct_full_state(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> torch.Tensor:
        """Reconstruct world-frame full state ``(..., 13+2N)`` from ``(aux_state, rep_state)``."""
        raise NotImplementedError

    def loss_blocks(
        self, rep_state: torch.Tensor, aux_state: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return named squared-error blocks: root_pos, root_ori, joint_pos, joint_vel."""
        raise NotImplementedError

    def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
        """Extract ``[qj, vj]`` of shape ``(..., 2N)`` from ``rep_state``."""
        raise NotImplementedError

    def compute_wm_obs(
        self,
        rep_state: torch.Tensor,
        joint_state: torch.Tensor,
        last_action: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Analytic noise-free proprio observation ``[g_b(3), w_b(3), qj-q0(N), vj(N), last_action(A)]``."""
        raise NotImplementedError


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
        raise NotImplementedError

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw normalized policy output to joint setpoint: ``action * action_scale + action_offset``."""
        raise NotImplementedError

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict velocity deltas with normalized MLP and integrate into ``(next_aux, next_rep)``."""
        raise NotImplementedError

    def normalizers(self) -> list[EmpiricalNormalization]:
        """Return ``[self.state_normalizer, self.action_normalizer]``."""
        raise NotImplementedError
