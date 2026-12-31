"""B9: Online Alternating SuperMimic Training Loop (Paper Algorithm A.1)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch

if sys.platform == "win32" and not torch.cuda.is_available():
    torch._dynamo.config.disable = True

from actor import MultiEncoderAE, build_mlp
from collector import DataCollector, build_buffer_schema
from evaluate import compare_imagined_vs_simulated, evaluate_policy_in_sim
from imagination import WorldModelEnv, sample_start
from infrastructure.b0 import make_env
from policy_learner import ActorCriticPolicyLearner, ActorCriticPolicyLearnerCfg
from replay_buffer import ReplayBuffer
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import make_motion_task
from supermimic.utils.helpers import extract_action_scale_offset, unpack_obs_dims
from wm_learner import WorldModelLearner, WorldModelLearnerCfg
from world_model import Dynamics, GenCoordRepresentation


class Ratio:
    """Rate controller returning how many updates to run at each environment step."""

    def __init__(self, ratio: float) -> None:
        self._ratio = ratio
        self._prev: float | None = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self._ratio == 0:
            return 0
        if self._ratio < 0:
            return 1
        if self._prev is None:
            self._prev = float(step)
            return 1
        repeats = int((step - self._prev) * self._ratio)
        self._prev += repeats / self._ratio
        return repeats


@dataclass
class SuperMimicTrainCfg:
    """Training configuration supporting both fast CPU smoke runs and paper-scale Level 3 runs."""

    num_envs: int = 2
    buffer_size: int = 256
    actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state"
    history_length: int = 1
    action_noise_std: float = 0.1
    termination_softness: float = 0.05

    latent_dim: int = 32
    dynamics_hidden_dims: tuple[int, ...] = (128, 128)
    actor_hidden_dims: tuple[int, ...] = (128, 64)
    critic_hidden_dims: tuple[int, ...] = (128, 64)
    latent_bc_weight: float = 0.0

    wm: WorldModelLearnerCfg = field(
        default_factory=lambda: WorldModelLearnerCfg(
            lr=3e-4, num_batches=2, batch_size=16, horizon=8
        )
    )
    policy: ActorCriticPolicyLearnerCfg = field(
        default_factory=lambda: ActorCriticPolicyLearnerCfg(
            lr=2e-4,
            num_batches=1,
            batch_size=16,
            horizon=16,
            gamma=0.99,
            lam=0.95,
            critic_epochs=3,
            critic_minibatches=2,
        )
    )
    max_iterations: int = 20
    updates_per_step: float = 1.0  # >0: Ratio(updates_per_step); <=0: 1 update every step
    log_interval: int = 5
    device: str = "cpu"
    seed: int = 42


class SuperMimicTrainer:
    """Complete end-to-end SuperMimic trainer assembling B1–B8 into Algorithm A.1."""

    def __init__(self, cfg: SuperMimicTrainCfg, env=None) -> None:
        self.cfg = cfg
        self.device = cfg.device
        torch.manual_seed(cfg.seed)

        self._owns_env = env is None
        self.env = make_env(num_envs=cfg.num_envs, device=cfg.device) if env is None else env
        base = self.env.unwrapped

        obs0, _ = self.env.reset()
        num_full_state, num_goals = unpack_obs_dims(obs0)
        num_actions = self.env.num_actions

        self.sim_context = SimContext.from_env(base)
        sim_ctx_dim = self.sim_context.output_dim
        default_q = base.scene["robot"].data.default_joint_pos[0].to(self.device)

        # B4: Representation + Deterministic Dynamics
        self.representation = GenCoordRepresentation(
            num_joints=num_actions,
            default_joint_pos=default_q,
            dt=base.step_dt,
            decimation=base.cfg.decimation,
            actor_obs_mode=cfg.actor_obs_mode,
            num_actions=num_actions,
        ).to(self.device)
        self.representation.bind(base, self.sim_context)

        scale, offset = extract_action_scale_offset(self.env)
        self.dynamics = Dynamics(
            representation=self.representation,
            num_actions=num_actions,
            sim_ctx_dim=sim_ctx_dim,
            action_scale=scale.to(self.device),
            action_offset=offset.to(self.device),
            hidden_dims=cfg.dynamics_hidden_dims,
        ).to(self.device)

        # B2: Actor + Critic
        self.task_specs = [make_motion_task(self.representation, num_goals)]
        obs_dim = (
            self.representation.rep_state_dim + num_actions
            if cfg.actor_obs_mode == "rep_state"
            else self.representation.proprio_obs_dim(num_actions)
        )
        self.actor = MultiEncoderAE(
            obs_dim=obs_dim,
            action_dim=num_actions,
            task_specs=self.task_specs,
            slot_mix={"motion": 1.0},
            latent_dim=cfg.latent_dim,
            hidden_dims=cfg.actor_hidden_dims,
            latent_bc_weight=cfg.latent_bc_weight,
            history_length=cfg.history_length,
        ).to(self.device)

        critic_input_dim = (
            self.representation.rep_state_dim + num_goals + sim_ctx_dim
        )
        self.critic = build_mlp(
            critic_input_dim, cfg.critic_hidden_dims, output_dim=1
        ).to(self.device)

        # B1: Replay Buffer
        schema = build_buffer_schema(
            full_state_dim=num_full_state,
            num_actions=num_actions,
            sim_ctx_dim=sim_ctx_dim,
            actor_obs_mode=cfg.actor_obs_mode,
            history_length=cfg.history_length,
            proprio_obs_dim=self.representation.proprio_obs_dim(num_actions),
        )
        self.replay_buffer = ReplayBuffer(
            schema=schema,
            buffer_size=cfg.buffer_size,
            num_envs=self.env.num_envs,
            device=self.device,
        )

        # B3: Data Collector
        self.collector = DataCollector(
            env=self.env,
            actor=self.actor,
            replay_buffer=self.replay_buffer,
            representation=self.representation,
            sim_context=self.sim_context,
            task_specs=self.task_specs,
            history_length=cfg.history_length,
            action_noise_std=cfg.action_noise_std,
            device=self.device,
        )

        # B5: World Model Learner
        self.wm_learner = WorldModelLearner(
            dynamics=self.dynamics,
            representation=self.representation,
            cfg=cfg.wm,
            device=self.device,
        )

        # B6: Differentiable Imagination Environment
        self.wm_env = WorldModelEnv(
            dynamics=self.dynamics,
            representation=self.representation,
            env=self.env,
            task_specs=self.task_specs,
            history_length=cfg.history_length,
            termination_softness=cfg.termination_softness,
        )

        # B7 & B8: Actor-Critic Policy Learner
        self.policy_learner = ActorCriticPolicyLearner(
            policy=self.actor,
            critic=self.critic,
            wm_env=self.wm_env,
            cfg=cfg.policy,
            device=self.device,
        )

    def _has_valid_wm_window(self) -> bool:
        """Check whether the replay buffer currently contains at least one valid WM window."""
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
            return False
        try:
            self.replay_buffer.sample(self.cfg.wm.horizon, 1)
            return True
        except RuntimeError:
            return False

    def train(self, max_iterations: int | None = None) -> list[dict[str, float]]:
        """Run the 3-phase alternating online training loop (Paper Algorithm A.1)."""
        iters = self.cfg.max_iterations if max_iterations is None else max_iterations
        should_train = Ratio(self.cfg.updates_per_step)
        self.collector.reset()
        history: list[dict[str, float]] = []

        for step in range(iters):
            # Phase 1: Collect real simulator transitions and update WM normalizers
            step_info = self.collector.collect_step()
            last_col = (self.replay_buffer._step - 1) % self.replay_buffer.buffer_size
            self.wm_learner.update_normalization(
                self.replay_buffer._storage["state"][:, last_col],
                self.replay_buffer._storage["action"][:, last_col],
            )

            record: dict[str, float] = {
                "step": float(step),
                "sim_reward": step_info["reward"].mean().item(),
            }

            # Phase 2 & Phase 3: Fit World Model -> Improve Actor & Critic in Imagination
            for _ in range(should_train(step)):
                if not self._has_valid_wm_window():
                    continue

                wm_batches = [
                    self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
                    for _ in range(self.cfg.wm.num_batches)
                ]
                wm_logs = self.wm_learner.update(wm_batches)

                starts = [
                    sample_start(
                        self.replay_buffer,
                        self.cfg.history_length,
                        self.cfg.policy.batch_size,
                    )
                    for _ in range(self.cfg.policy.num_batches)
                ]
                policy_logs = self.policy_learner.update(starts)

                for k, v in (wm_logs | policy_logs).items():
                    record[k] = float(v.item())

            history.append(record)
            if (step + 1) % self.cfg.log_interval == 0 or step == iters - 1:
                wm_l = record.get("Loss/state", float("nan"))
                pol_r = record.get("Policy/reward", float("nan"))
                val_l = record.get("Policy/value_function", float("nan"))
                print(
                    f"[Iter {step + 1:4d}/{iters}] "
                    f"sim_rew={record['sim_reward']:.4f} | "
                    f"wm_loss={wm_l:.4f} | "
                    f"imag_rew={pol_r:.4f} | "
                    f"critic_loss={val_l:.4f}"
                )

        return history

    def save_checkpoint(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dynamics": self.dynamics.state_dict(),
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "sim_context": self.sim_context.state_dict(),
            },
            out,
        )
        return out

    def close(self) -> None:
        if self._owns_env:
            self.env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local SuperMimic training loop")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=32)
    args = parser.parse_args()

    cfg = SuperMimicTrainCfg(max_iterations=args.iterations)
    trainer = SuperMimicTrainer(cfg)
    try:
        before = evaluate_policy_in_sim(
            trainer.env,
            trainer.actor,
            trainer.representation,
            trainer.task_specs,
            num_steps=args.eval_steps,
            history_length=cfg.history_length,
            device=cfg.device,
        )
        print("[Eval before training]", before)

        trainer.train()

        after = evaluate_policy_in_sim(
            trainer.env,
            trainer.actor,
            trainer.representation,
            trainer.task_specs,
            num_steps=args.eval_steps,
            history_length=cfg.history_length,
            device=cfg.device,
        )
        print("[Eval after training] ", after)

        gap = compare_imagined_vs_simulated(
            trainer.env,
            trainer.wm_env,
            trainer.actor,
            trainer.representation,
            trainer.sim_context,
            trainer.task_specs,
            horizon=8,
            device=cfg.device,
        )
        print("[Imagined vs Sim gap] ", gap)
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
