"""B5: World Model Training (Supervised k-step Autoregressive Rollout + Bryson's Rule Loss)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from tensordict import TensorDict


def _average_grads(params: list[torch.nn.Parameter]) -> None:
    """Average parameter gradients across DDP ranks (no-op on single GPU / CPU)."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    if dist.get_world_size() <= 1:
        return
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

if TYPE_CHECKING:
    from world_model import Dynamics, GenCoordRepresentation


@dataclass
class WorldModelLearnerCfg:
    lr: float = 2e-4
    num_batches: int = 10
    batch_size: int = 2048
    horizon: int = 8
    max_grad_norm: float = 1.0

    # Bryson's rule nominal errors (1 / nominal_error^2 per channel group)
    nominal_error_root_pose_pos: float = 0.01
    nominal_error_root_pose_ori: float = 0.02
    nominal_error_joint_pos: float = 0.1
    nominal_error_joint_vel: float = 3.14


class WorldModelLearner:
    """Trains the deterministic Dynamics model via multi-step autoregressive rollouts (Paper Eq. 1)."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        cfg: WorldModelLearnerCfg,
        device: str = "cpu",
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.cfg = cfg
        self.device = device

        self._all_params = list(dynamics.parameters())
        self.optimizer = torch.optim.Adam(self._all_params, lr=self.cfg.lr)

        # Bryson's rule: weight_g = 1 / nominal_error_g^2
        self.loss_group_weights: dict[str, float] = {
            name: 1.0 / (getattr(cfg, attr) ** 2)
            for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
        }

    def update_normalization(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> None:
        """Update state & processed-action normalizers from fresh simulator data."""
        rep_states = self.representation.represent(states.to(self.device))
        rep_states_flat = rep_states.reshape(-1, rep_states.shape[-1])
        actions_flat = actions.to(self.device).reshape(-1, actions.shape[-1])

        normalizers = self.dynamics.normalizers()
        for norm in normalizers:
            norm.train()
        self.dynamics.state_normalizer.update(rep_states_flat)
        self.dynamics.action_normalizer.update(self.dynamics.proc(actions_flat))
        for norm in normalizers:
            norm.eval()

    def rollout(
        self,
        init_rep_state: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive rollout over logged actions ``actions[:, 0 : L-1]``.

        Starts from the logged state at index 0 and feeds the model's own
        predicted state back at every subsequent step.
        Returns ``(pred_rep_states, pred_aux_states)`` of length ``L - 1``.
        """
        rep_state, aux = init_rep_state, init_aux
        pred_rep_states: list[torch.Tensor] = []
        pred_aux_states: list[torch.Tensor] = []
        for k in range(actions.shape[1] - 1):
            aux, rep_state = self.dynamics(rep_state, actions[:, k], aux, sim_ctx)
            pred_rep_states.append(rep_state)
            pred_aux_states.append(aux)
        return torch.stack(pred_rep_states, dim=1), torch.stack(pred_aux_states, dim=1)

    def compute_losses(
        self,
        pred_rep_states: torch.Tensor,
        pred_aux_states: torch.Tensor,
        gt_rep_states: torch.Tensor,
        gt_aux_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Bryson's-rule weighted state loss and per-group MSEs (Paper Eq. 1)."""
        pred_blocks = self.representation.loss_blocks(pred_rep_states, pred_aux_states)
        gt_blocks = self.representation.loss_blocks(gt_rep_states, gt_aux_states)
        sq_errs = {
            name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks
        }
        group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
        widths = torch.stack(
            [group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()]
        )
        weights = torch.stack(
            [group_mse.new_full((), self.loss_group_weights[name]) for name in sq_errs]
        )
        loss_state = (group_mse * weights * widths).sum() / widths.sum()
        return loss_state, group_mse

    def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        """Run supervised world-model gradient steps over an iterable of replay windows."""
        self.dynamics.train()
        for p in self._all_params:
            p.requires_grad_(True)

        stats: list[torch.Tensor] = []
        for td in data:
            full_states = td["state"].to(self.device)
            actions = td["action"].to(self.device)
            sim_ctx = td["sim_ctx"][:, 0].to(self.device)

            all_rep_states = self.representation.represent(full_states)
            all_aux_states = self.representation.extract_aux_state(full_states)

            pred_rep, pred_aux = self.rollout(
                all_rep_states[:, 0], actions, all_aux_states[:, 0], sim_ctx
            )
            loss_state, group_mse = self.compute_losses(
                pred_rep, pred_aux, all_rep_states[:, 1:], all_aux_states[:, 1:]
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss_state.backward()
            _average_grads(self._all_params)
            torch.nn.utils.clip_grad_norm_(
                self._all_params, max_norm=self.cfg.max_grad_norm
            )
            self.optimizer.step()

            stats.append(torch.cat([loss_state.unsqueeze(0), group_mse]).detach())

        if not stats:
            raise ValueError("WorldModelLearner.update received an empty data iterable")

        names = ["state", *self.loss_group_weights]
        means = torch.stack(stats).mean(0)
        return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

    @torch.no_grad()
    def evaluate_horizon_errors(self, window: TensorDict) -> dict[str, torch.Tensor]:
        """Measure per-step weighted state error across the window horizon (diagnostic)."""
        self.dynamics.eval()
        full_states = window["state"].to(self.device)
        actions = window["action"].to(self.device)
        sim_ctx = window["sim_ctx"][:, 0].to(self.device)

        all_rep = self.representation.represent(full_states)
        all_aux = self.representation.extract_aux_state(full_states)
        pred_rep, pred_aux = self.rollout(all_rep[:, 0], actions, all_aux[:, 0], sim_ctx)

        per_step: list[torch.Tensor] = []
        for k in range(pred_rep.shape[1]):
            step_loss, _ = self.compute_losses(
                pred_rep[:, k : k + 1],
                pred_aux[:, k : k + 1],
                all_rep[:, k + 1 : k + 2],
                all_aux[:, k + 1 : k + 2],
            )
            per_step.append(step_loss)
        per_step_tensor = torch.stack(per_step)
        return {
            "per_step_loss": per_step_tensor,
            "mean_loss": per_step_tensor.mean(),
        }
