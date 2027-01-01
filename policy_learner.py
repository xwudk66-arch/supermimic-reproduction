"""B7 & B8: Critic, GAE lambda-Return (Paper Eq. 3), and BPTT Actor Optimization (Paper Eq. 2)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn as nn
from tensordict import TensorDict


def _average_grads(params: list[nn.Parameter]) -> None:
    """Average parameter gradients across DDP ranks (no-op on single GPU / CPU)."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    if dist.get_world_size() <= 1:
        return
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

if TYPE_CHECKING:
    from imagination import WorldModelEnv


@dataclass
class BpttPolicyLearnerCfg:
    lr: float = 2e-4
    num_batches: int = 1
    batch_size: int = 4096
    horizon: int = 32
    gamma: float = 1.0
    survival_masking: bool = True
    beta2: float = 0.95
    max_grad_norm: float = 1.0
    grad_clip_value: float = 0.1


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4


def gae_returns(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Compute time-major GAE lambda-returns ``R_t = A_t + V(s_t)`` (Paper Eq. 3).

    Args:
        values: ``(H, B, 1)`` critic values ``V(s_0..s_{H-1})``
        last_value: ``(B, 1)`` terminal bootstrap value ``V(s_H)``
        rewards: ``(H, B, 1)`` imagined step rewards ``r_1..r_H``
        dones: ``(H, B, 1)`` soft termination probabilities ``d_1..d_H`` in ``[0, 1]``
        gamma: discount factor (paper default 0.99)
        lam: GAE lambda (paper default 0.95)

    Returns:
        ``(H, B, 1)`` target returns matching Eq. 3:
        ``R_t = r_{t+1} + gamma * (1 - d_{t+1}) * ((1 - lam) * V_{t+1} + lam * R_{t+1})``.
    """
    returns = torch.empty_like(values)
    advantage = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(values.shape[0])):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + not_done * gamma * next_value - values[t]
        advantage = delta + not_done * gamma * lam * advantage
        returns[t] = advantage + values[t]
        next_value = values[t]
    return returns


class BpttPolicyLearner:
    """Optimizes a deterministic Actor by BPTT through a frozen WorldModelEnv (Paper Eq. 2)."""

    def __init__(
        self,
        policy: nn.Module,
        wm_env: WorldModelEnv,
        cfg: BpttPolicyLearnerCfg,
        device: str = "cpu",
    ) -> None:
        self.actor = policy
        self.wm_env = wm_env
        self.cfg = cfg
        self.device = device
        self.actor_params = list(self.actor.parameters())
        self.actor_optimizer = torch.optim.Adam(
            self.actor_params, lr=self.cfg.lr, betas=(0.9, self.cfg.beta2)
        )

    def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        """Imagine rollouts from replay ``starts`` and update Actor (and Critic if present)."""
        self.actor.train()
        for module in (self.wm_env.dynamics, self.wm_env.representation):
            module.eval()
            module.requires_grad_(False)

        totals: dict[str, torch.Tensor] = {}
        count = 0
        for start in starts:
            count += 1
            batch_stats = self._train_batch(start.to(self.device))
            for k, v in batch_stats.items():
                totals[k] = totals[k] + v if k in totals else v

        if count == 0:
            raise ValueError("PolicyLearner.update received an empty starts iterable")

        reward = (
            totals.pop("return")
            / self.cfg.horizon
            / count
            / self.wm_env.representation.dt
        )
        return {"Policy/reward": reward} | {
            f"Policy/{k}": v / count for k, v in totals.items()
        }

    def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        obs = self.wm_env.reset(start)
        ret: torch.Tensor | float = 0.0
        aux_loss: torch.Tensor | float = 0.0
        survival: torch.Tensor | float = 1.0
        rollout: list[TensorDict] = []

        term_prob = torch.zeros(obs.shape[0], device=obs.device)
        for t in range(cfg.horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                actions = self.actor(obs).float()
            next_obs, reward, term_prob = self.wm_env.step(actions)
            step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
            rollout.append(TensorDict(step, batch_size=reward.shape).detach())

            ret = ret + (cfg.gamma**t) * survival * reward
            aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
            if cfg.survival_masking:
                survival = survival * (1.0 - term_prob)
            obs = next_obs

        ret = ret + self._bootstrap(obs, survival, term_prob)
        loss = (-ret + aux_loss).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _average_grads(self.actor_params)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.actor_params, max_norm=cfg.max_grad_norm
        )
        if cfg.grad_clip_value > 0.0:
            torch.nn.utils.clip_grad_value_(self.actor_params, cfg.grad_clip_value)
        self.actor_optimizer.step()

        return {
            "return": ret.mean().detach(),
            "grad_norm": grad_norm.detach(),
            **self._fit_critic(rollout, obs),
            **getattr(self.actor, "auxiliary_stats", lambda: {})(),
        }

    def _bootstrap(
        self, obs: TensorDict, survival: torch.Tensor | float, term_prob: torch.Tensor
    ) -> torch.Tensor | float:
        del obs, survival, term_prob
        return 0.0

    def _fit_critic(
        self, rollout: list[TensorDict], last_obs: TensorDict
    ) -> dict[str, torch.Tensor]:
        del rollout, last_obs
        return {}


class ActorCriticPolicyLearner(BpttPolicyLearner):
    """Short-horizon Actor-Critic via BPTT + frozen terminal critic bootstrap + GAE critic fit."""

    def __init__(
        self,
        policy: nn.Module,
        critic: nn.Module,
        wm_env: WorldModelEnv,
        cfg: ActorCriticPolicyLearnerCfg,
        device: str = "cpu",
    ) -> None:
        super().__init__(policy, wm_env, cfg, device=device)
        self.cfg: ActorCriticPolicyLearnerCfg = cfg
        self.critic = critic
        self.critic_params = list(self.critic.parameters())
        self.critic_optimizer = torch.optim.Adam(self.critic_params, lr=self.cfg.lr)
        self._v_max = self.wm_env.max_step_reward / (1.0 - self.cfg.gamma)

    def _bootstrap(
        self, obs: TensorDict, survival: torch.Tensor | float, term_prob: torch.Tensor
    ) -> torch.Tensor:
        # Freeze critic weights during actor backward, while keeping input gradient w.r.t. obs["critic"]!
        self.critic.requires_grad_(False)
        value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
        alive = survival if self.cfg.survival_masking else (1.0 - term_prob)
        return (self.cfg.gamma**self.cfg.horizon) * value * alive

    def _fit_critic(
        self, rollout: list[TensorDict], last_obs: TensorDict
    ) -> dict[str, torch.Tensor]:
        steps = torch.stack(rollout)  # (H, B)
        with torch.no_grad():
            values = self.critic(steps["critic"])
            last_value = self.critic(last_obs["critic"])
            returns = gae_returns(
                values,
                last_value,
                steps["reward"].unsqueeze(-1),
                steps["done"].unsqueeze(-1),
                self.cfg.gamma,
                self.cfg.lam,
            ).clamp(max=self._v_max)

        obs_flat = steps["critic"].flatten(0, 1).detach()
        ret_flat = returns.flatten(0, 1).detach()
        num_mb = max(1, min(self.cfg.critic_minibatches, len(ret_flat)))
        usable = (len(ret_flat) // num_mb) * num_mb

        self.critic.requires_grad_(True)
        losses: list[torch.Tensor] = []
        for _ in range(self.cfg.critic_epochs):
            perm = torch.randperm(usable, device=ret_flat.device)
            for idx in perm.view(num_mb, -1):
                pred = self.critic(obs_flat[idx])
                loss = (ret_flat[idx] - pred).pow(2).mean()
                self.critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                _average_grads(self.critic_params)
                torch.nn.utils.clip_grad_norm_(
                    self.critic_params, max_norm=self.cfg.max_grad_norm
                )
                self.critic_optimizer.step()
                losses.append(loss.detach())
        return {"value_function": torch.stack(losses).mean()}
