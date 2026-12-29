"""B2 learner workspace: Goal-conditioned Multi-Encoder Actor Network."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

if TYPE_CHECKING:
    from supermimic.tasks.task_spec import TaskSpec


def build_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...],
    output_dim: int,
) -> nn.Sequential:
    """Build an MLP: ``input_dim -> (Linear -> LayerNorm -> GELU)* -> Linear(output_dim)``."""
    raise NotImplementedError


class MultiEncoderAE(nn.Module):
    """Per-task goal encoders + shared decoder, with tanh-bounded latent."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        task_specs: list[TaskSpec],
        slot_mix: dict[str, float],
        latent_dim: int,
        hidden_dims: tuple[int, ...],
        latent_bc_weight: float,
        history_length: int,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
        """Validate and set fractional slot allocation per task."""
        raise NotImplementedError

    def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
        """Return contiguous ``(lo, hi)`` ranges per task; last absorbs remainder."""
        raise NotImplementedError

    def forward(self, obs_td: TensorDict) -> torch.Tensor:
        """Encode per-slot goals, bound latent with tanh, and decode with obs history."""
        raise NotImplementedError

    def _compute_aux_loss(
        self, obs_td: TensorDict, slots: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Compute per-sample latent BC loss pulling non-anchor latents toward anchor."""
        raise NotImplementedError

    def auxiliary_loss(self) -> torch.Tensor:
        """Return the per-sample auxiliary loss tensor from the latest forward pass."""
        raise NotImplementedError

    def auxiliary_stats(self) -> dict[str, torch.Tensor]:
        """Return scalar logging stats for the latest auxiliary loss."""
        raise NotImplementedError

    def update_normalization(self, obs_td: TensorDict) -> None:
        """Update obs_normalizer (newest frame) and active per-task goal_normalizers."""
        raise NotImplementedError
