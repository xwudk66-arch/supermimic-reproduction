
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
    layers = []
    i_dim = input_dim
    for dm in hidden_dims:
        o_dim = dm
        layers.append(nn.Linear(i_dim, o_dim))
        layers.append(nn.LayerNorm(o_dim))
        layers.append(nn.GELU())
        i_dim = dm
    o_dim = output_dim
    layers.append(nn.Linear(i_dim, o_dim))
    mlp = nn.Sequential(*layers)
    return mlp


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
        if not task_specs:
            raise ValueError("The targetting tasks are empty, check your input!")
        super().__init__()
        self.obs_dim = obs_dim
        self.history_length = history_length
        self.latent_dim = latent_dim
        self.latent_bc_weight = latent_bc_weight
        self.task_specs = task_specs
        self._task_names = [ts.name for ts in self.task_specs]
        self._anchor = self._task_names[0]
        self._aux_loss = torch.zeros(0)
        self.obs_normalizer = EmpiricalNormalization(obs_dim)
        self.goal_normalizers = nn.ModuleDict()
        self.encoders = nn.ModuleDict()
        self.decoder = build_mlp(latent_dim + history_length * obs_dim, hidden_dims, action_dim)
        for ts in self.task_specs:
            self.goal_normalizers[ts.name] = EmpiricalNormalization(ts.goal_dim)
            self.encoders[ts.name] = build_mlp(ts.goal_dim, hidden_dims, latent_dim)
        self.set_slot_mix(slot_mix)


    def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
        if set(slot_mix) - set(self._task_names):
            raise ValueError
        fractions = []
        for name in self._task_names:
            if slot_mix.get(name, 0.0) < 0.0:
                raise ValueError
            fractions.append(slot_mix.get(name, 0.0))
        if abs(sum(fractions) - 1.0) > 1e-6:
            raise ValueError
        self._slot_fractions = fractions
        return None
    
    def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
        """Return contiguous ``(lo, hi)`` ranges per task; last absorbs remainder."""
        ranges = []
        off = 0
        for i in range(len(self._slot_fractions)):
            frac = self._slot_fractions[i]
            if i == len(self._slot_fractions) - 1:
                hi = batch_size
            else:
                hi = off + int(round(batch_size * frac))
            ranges.append((off, hi))
            off = hi
        return ranges

    def forward(self, obs_td: TensorDict) -> torch.Tensor:
        """Encode per-slot goals, bound latent with tanh, and decode with obs history."""
        slots = self.slot_ranges(obs_td.shape[0])
        enc_outs = []
        for name, (lo, hi) in zip(self._task_names, slots):
            if lo == hi:
                continue
            else:
                enc_outs.append(self.encoders[name](self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])))
        self._aux_loss = self._compute_aux_loss(obs_td, slots)
        enc_outs = torch.cat(enc_outs, dim=0)
        z = torch.tanh(enc_outs)
        history_n = self.obs_normalizer(obs_td["history"])
        history_flat = history_n.flatten(start_dim=1)
        action_ts = self.decoder(torch.cat([z, history_flat], dim=-1))
        return action_ts

    def _compute_aux_loss(
        self, obs_td: TensorDict, slots: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Compute per-sample latent BC loss pulling non-anchor latents toward anchor."""
        out = torch.zeros(obs_td.shape[0], device=obs_td.device)
        if not self.training or self.latent_bc_weight == 0.0:
            return out
        anchor = self._anchor
        anchor_goal_d = self.goal_normalizers[anchor](
            obs_td[f"goal_{anchor}"]
        ).detach()
        for name, (lo, hi) in zip(self._task_names, slots, strict=True):
            if name == anchor or lo == hi:
                continue
            goal_n_d = self.goal_normalizers[name](
                obs_td[f"goal_{name}"][lo:hi]
            ).detach()
            z = torch.tanh(self.encoders[name](goal_n_d))
            with torch.no_grad():
                z_anchor = torch.tanh(self.encoders[anchor](anchor_goal_d[lo:hi]))
            out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
        return out

    def auxiliary_loss(self) -> torch.Tensor:
        """Return the per-sample auxiliary loss tensor from the latest forward pass."""
        return self._aux_loss

    def auxiliary_stats(self) -> dict[str, torch.Tensor]:
        """Return scalar logging stats for the latest auxiliary loss."""
        if self._aux_loss.numel() == 0:
            return {}
        return {"bc_loss": self._aux_loss.mean().detach()}

    def update_normalization(self, obs_td: TensorDict) -> None:
        """Update obs_normalizer (newest frame) and active per-task goal_normalizers."""
        obs = obs_td["history"][:, -1]
        self.obs_normalizer.update(obs)
        for name, (lo, hi) in zip(
            self._task_names, self.slot_ranges(obs.shape[0]), strict=True
        ):
            if lo == hi:
                continue
            self.goal_normalizers[name].update(obs_td[f"goal_{name}"][lo:hi])
