"""B9: Online Alternating SuperMimic Training Loop (Paper Algorithm A.1).

Supports fast local CPU smoke runs, single-GPU runs, and multi-GPU data-parallel
training via ``torchrun`` (Paper Table A.5: averaged gradients across GPUs,
TF32, ReturnSampler, cosine LR schedule, periodic strict Appendix F.1 per-clip
evaluation, and checkpoint save/resume).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist

if sys.platform == "win32" and not torch.cuda.is_available():
    torch._dynamo.config.disable = True

from actor import MultiEncoderAE, build_mlp
from collector import DataCollector, build_buffer_schema
from evaluate import (
    compare_imagined_vs_simulated,
    evaluate_clips_strict,
    evaluate_policy_in_sim,
)
from imagination import WorldModelEnv, sample_start
from infrastructure.b0 import make_env
from policy_learner import ActorCriticPolicyLearner, ActorCriticPolicyLearnerCfg
from replay_buffer import ReplayBuffer
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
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
    """Training configuration supporting CPU smoke, 1-GPU, and 2-GPU DDP runs."""

    num_envs: int = 2
    buffer_size: int = 256
    motion_file: str | list[str] | None = None
    sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "uniform"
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
    updates_per_step: float = 1.0  # used when replay_ratio is None
    replay_ratio: float | None = None  # paper Table A.5: 16.0 -> UTD = 0.4
    lr_cosine_decay: bool = False
    lr_decay_iters: int = 250_000
    lr_min_ratio: float = 0.03
    use_tf32: bool = True
    use_compile: bool = False

    log_interval: int = 5
    eval_interval: int = 0
    eval_num_envs: int = 1
    save_interval: int = 0
    save_dir: str | None = None
    device: str = "cpu"
    seed: int = 42


def make_gpu_preset(
    preset: Literal["gpu-walk", "gpu-lafan1", "gpu-lafan1-ddp", "gpu-lafan1-proprio-ddp"],
    *,
    motion_file: str | list[str] | None = None,
    device: str = "cuda:0",
    num_envs: int | None = None,
    max_iterations: int | None = None,
    save_dir: str | None = None,
) -> SuperMimicTrainCfg:
    """Build paper-aligned GPU configs for 48 GB RTX 4090 (1-GPU or 2-GPU DDP)."""
    if preset == "gpu-walk":
        return SuperMimicTrainCfg(
            num_envs=2048 if num_envs is None else num_envs,
            buffer_size=500,
            motion_file=motion_file,
            sampling_mode="return",
            actor_obs_mode="rep_state",
            history_length=1,
            action_noise_std=0.1,
            termination_softness=0.05,
            latent_dim=32,
            dynamics_hidden_dims=(1024, 1024, 1024),
            actor_hidden_dims=(1024, 512, 256),
            critic_hidden_dims=(256, 128),
            wm=WorldModelLearnerCfg(lr=2e-4, num_batches=8, batch_size=1024, horizon=8),
            policy=ActorCriticPolicyLearnerCfg(
                lr=2e-4,
                num_batches=1,
                batch_size=2048,
                horizon=32,
                gamma=0.99,
                lam=0.95,
                critic_epochs=5,
                critic_minibatches=4,
            ),
            max_iterations=3000 if max_iterations is None else max_iterations,
            replay_ratio=16.0,
            lr_cosine_decay=True,
            lr_decay_iters=3000 if max_iterations is None else max_iterations,
            lr_min_ratio=0.1,
            use_tf32=True,
            use_compile=True,
            log_interval=50,
            eval_interval=500,
            eval_num_envs=1,
            save_interval=500,
            save_dir="runs/gpu_walk" if save_dir is None else save_dir,
            device=device,
        )
    if preset in ("gpu-lafan1-ddp", "gpu-lafan1-proprio-ddp"):
        # Exact Paper Table A.4 & Table A.5 scale across 2x 48 GB RTX 4090:
        # 2048 envs/GPU * 2 = 4096 envs; 5 WM batches/GPU * 2 = 10x2048;
        # 2048 policy batch/GPU * 2 = 4096 rollouts; LR = sqrt(2) * 2e-4;
        # UTD = 2048 / 5 / 2048 / 8 * 16 = 0.4; cosine decay over 250,000 iters.
        is_proprio = preset == "gpu-lafan1-proprio-ddp"
        lr_2gpu = math.sqrt(2.0) * 2e-4
        return SuperMimicTrainCfg(
            num_envs=2048 if num_envs is None else num_envs,
            buffer_size=1000,
            motion_file=motion_file,
            sampling_mode="return",
            actor_obs_mode="proprio" if is_proprio else "rep_state",
            history_length=10 if is_proprio else 1,
            action_noise_std=0.1,
            termination_softness=0.05,
            latent_dim=32,
            dynamics_hidden_dims=(2048, 2048, 2048),
            actor_hidden_dims=(2048, 1024, 512, 256),
            critic_hidden_dims=(256, 128),
            wm=WorldModelLearnerCfg(lr=lr_2gpu, num_batches=5, batch_size=2048, horizon=8),
            policy=ActorCriticPolicyLearnerCfg(
                lr=lr_2gpu,
                num_batches=1,
                batch_size=2048,
                horizon=32,
                gamma=0.99,
                lam=0.95,
                critic_epochs=5,
                critic_minibatches=4,
            ),
            max_iterations=25_000 if max_iterations is None else max_iterations,
            replay_ratio=16.0,
            lr_cosine_decay=True,
            lr_decay_iters=250_000,
            lr_min_ratio=0.03,
            use_tf32=True,
            use_compile=True,
            log_interval=100,
            eval_interval=2500,
            eval_num_envs=40,
            save_interval=2500,
            save_dir=(
                ("runs/gpu_lafan1_proprio_ddp" if is_proprio else "runs/gpu_lafan1_ddp")
                if save_dir is None
                else save_dir
            ),
            device=device,
        )
    # gpu-lafan1: single 48 GB RTX 4090 preset
    return SuperMimicTrainCfg(
        num_envs=2048 if num_envs is None else num_envs,
        buffer_size=1000,
        motion_file=motion_file,
        sampling_mode="return",
        actor_obs_mode="rep_state",
        history_length=1,
        action_noise_std=0.1,
        termination_softness=0.05,
        latent_dim=32,
        dynamics_hidden_dims=(2048, 2048, 2048),
        actor_hidden_dims=(2048, 1024, 512, 256),
        critic_hidden_dims=(256, 128),
        wm=WorldModelLearnerCfg(lr=2e-4, num_batches=8, batch_size=2048, horizon=8),
        policy=ActorCriticPolicyLearnerCfg(
            lr=2e-4,
            num_batches=1,
            batch_size=2048,
            horizon=32,
            gamma=0.99,
            lam=0.95,
            critic_epochs=5,
            critic_minibatches=4,
        ),
        max_iterations=15_000 if max_iterations is None else max_iterations,
        replay_ratio=16.0,
        lr_cosine_decay=True,
        lr_decay_iters=250_000,
        lr_min_ratio=0.03,
        use_tf32=True,
        use_compile=True,
        log_interval=100,
        eval_interval=2000,
        eval_num_envs=40,
        save_interval=1000,
        save_dir="runs/gpu_lafan1" if save_dir is None else save_dir,
        device=device,
    )


class SuperMimicTrainer:
    """Complete end-to-end SuperMimic trainer assembling B1–B8 into Algorithm A.1."""

    def __init__(self, cfg: SuperMimicTrainCfg, env=None) -> None:
        self.cfg = cfg
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.is_distributed = self.world_size > 1
        self._owns_pg = False

        if self.is_distributed:
            if not dist.is_initialized():
                torch.cuda.set_device(self.local_rank)
                dist.init_process_group(
                    backend="nccl",
                    timeout=datetime.timedelta(minutes=30),
                )
                self._owns_pg = True
            self.device = f"cuda:{self.local_rank}"
            self.cfg.device = self.device
        else:
            self.device = cfg.device

        self.is_main = self.rank == 0
        torch.manual_seed(cfg.seed + self.rank * 1000)
        if cfg.use_tf32 and "cuda" in self.device and torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._owns_env = env is None
        self.env = (
            make_env(
                num_envs=cfg.num_envs,
                device=self.device,
                motion_file=cfg.motion_file,
                play=False,
                sampling_mode=cfg.sampling_mode,
            )
            if env is None
            else env
        )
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

        if self.is_distributed:
            self._broadcast_models()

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
        if cfg.use_compile and "cuda" in self.device and torch.cuda.is_available():
            self.wm_env.step = torch.compile(self.wm_env.step)
            self.wm_env.reset = torch.compile(self.wm_env.reset)

        # B7 & B8: Actor-Critic Policy Learner
        self.policy_learner = ActorCriticPolicyLearner(
            policy=self.actor,
            critic=self.critic,
            wm_env=self.wm_env,
            cfg=cfg.policy,
            device=self.device,
        )

        # Optional Appendix D.1 ReturnSampler for multi-clip / hard-segment focus
        self._sampler: ReturnSampler | None = None
        if cfg.sampling_mode == "return":
            motion_cmd = base.command_manager.get_term("motion")
            if motion_cmd.cfg.sampling_mode == "external":
                self._sampler = ReturnSampler(
                    cfg=ReturnSamplerCfg(),
                    bin_count=motion_cmd.bin_count,
                    frame_count=motion_cmd.motion.time_step_total,
                    num_envs=self.env.num_envs,
                    max_step_reward=self.wm_env.max_step_reward,
                    device=self.device,
                )

        self._eval_env: Any | None = None

    def _broadcast_models(self) -> None:
        """Broadcast parameters and buffers of dynamics/actor/critic from rank 0."""
        for module in (self.dynamics, self.actor, self.critic):
            for p in module.parameters():
                dist.broadcast(p.data, src=0)
            for b in module.buffers():
                dist.broadcast(b.data, src=0)

    def _sync_normalizers(self) -> None:
        """Keep running normalizer statistics aligned across DDP ranks."""
        if not self.is_distributed:
            return
        norms = [
            *self.dynamics.normalizers(),
            self.actor.obs_normalizer,
            *self.actor.goal_normalizers.values(),
        ]
        for norm in norms:
            for b in norm.buffers():
                if b.is_floating_point():
                    dist.all_reduce(b.data, op=dist.ReduceOp.AVG)
                else:
                    dist.broadcast(b.data, src=0)

    def _has_valid_wm_window(self) -> bool:
        """Check whether the replay buffer currently contains at least one valid WM window."""
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
            return False
        try:
            self.replay_buffer.sample(self.cfg.wm.horizon, 1)
            return True
        except RuntimeError:
            return False

    def _compute_update_ratio(self) -> float:
        if self.cfg.replay_ratio is not None:
            return (
                self.env.num_envs
                / self.cfg.wm.num_batches
                / self.cfg.wm.batch_size
                / self.cfg.wm.horizon
                * self.cfg.replay_ratio
            )
        return self.cfg.updates_per_step

    def _apply_lr_schedule(self, step: int) -> float:
        if not self.cfg.lr_cosine_decay:
            return 1.0
        progress = min(step / max(self.cfg.lr_decay_iters, 1), 1.0)
        factor = self.cfg.lr_min_ratio + 0.5 * (1.0 - self.cfg.lr_min_ratio) * (
            1.0 + math.cos(math.pi * progress)
        )
        for pg in self.wm_learner.optimizer.param_groups:
            pg["lr"] = self.cfg.wm.lr * factor
        for pg in self.policy_learner.actor_optimizer.param_groups:
            pg["lr"] = self.cfg.policy.lr * factor
        for pg in self.policy_learner.critic_optimizer.param_groups:
            pg["lr"] = self.cfg.policy.lr * factor
        return factor

    def run_strict_eval(self) -> dict[str, Any]:
        """Run strict Paper Appendix F.1 evaluation on a clean play=True env."""
        if self._eval_env is None:
            self._eval_env = make_env(
                num_envs=self.cfg.eval_num_envs,
                device=self.device,
                motion_file=self.cfg.motion_file,
                play=True,
            )
        return evaluate_clips_strict(
            self._eval_env,
            self.actor,
            self.representation,
            self.task_specs,
            history_length=self.cfg.history_length,
            device=self.device,
        )

    def train(self, max_iterations: int | None = None) -> list[dict[str, float]]:
        """Run the 3-phase alternating online training loop (Paper Algorithm A.1)."""
        iters = self.cfg.max_iterations if max_iterations is None else max_iterations
        should_train = Ratio(self._compute_update_ratio())
        self.collector.reset()
        history: list[dict[str, float]] = []

        save_root = Path(self.cfg.save_dir) if (self.cfg.save_dir and self.is_main) else None
        metrics_file = None
        if save_root is not None:
            save_root.mkdir(parents=True, exist_ok=True)
            cfg_dump = asdict(self.cfg)
            cfg_dump["world_size"] = self.world_size
            (save_root / "config.json").write_text(
                json.dumps(cfg_dump, indent=2, default=str), encoding="utf-8"
            )
            metrics_file = (save_root / "metrics.jsonl").open("a", encoding="utf-8")

        base = self.env.unwrapped
        motion_cmd = base.command_manager.get_term("motion")
        t_start = time.time()
        eval_time_total = 0.0
        last_record_losses: dict[str, float] = {}
        best_eval_return = -float("inf")

        try:
            for step in range(iters):
                lr_scale = self._apply_lr_schedule(step)

                # Phase 1: Collect real simulator transitions and update WM normalizers
                motion_times_before = motion_cmd.time_steps.to(self.device).clone()
                step_info = self.collector.collect_step()
                last_col = (self.replay_buffer._step - 1) % self.replay_buffer.buffer_size
                self.wm_learner.update_normalization(
                    self.replay_buffer._storage["state"][:, last_col],
                    self.replay_buffer._storage["action"][:, last_col],
                )
                self._sync_normalizers()

                # Optional Appendix D.1 ReturnSampler update
                if self._sampler is not None:
                    term_mgr = base.termination_manager
                    truncated = step_info["truncated"].to(self.device, torch.bool)
                    terminated = step_info["terminated"].to(self.device, torch.bool)
                    clip_end = term_mgr.get_term("motion_end").to(self.device, torch.bool)
                    weights = self._sampler.record(
                        motion_times_before,
                        step_info["reward"].to(self.device),
                        terminated,
                        clip_end,
                        truncated & ~clip_end,
                    )
                    if weights is not None:
                        motion_cmd.set_sampling_distribution(weights)

                record: dict[str, float] = {
                    "step": float(step),
                    "elapsed_s": time.time() - t_start,
                    "train_only_s": time.time() - t_start - eval_time_total,
                    "lr_scale": lr_scale,
                    "sim_reward": step_info["reward"].mean().item(),
                    **last_record_losses,
                }

                # Phase 2 & Phase 3: Fit World Model -> Improve Actor & Critic in Imagination
                n_updates = should_train(step)
                for _ in range(n_updates):
                    can_sample = self._has_valid_wm_window()
                    if self.is_distributed:
                        flag = torch.tensor(
                            [1 if can_sample else 0], dtype=torch.int32, device=self.device
                        )
                        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                        can_sample = bool(flag.item() == 1)
                    if not can_sample:
                        continue

                    wm_batches = [
                        self.replay_buffer.sample(
                            self.cfg.wm.horizon, self.cfg.wm.batch_size
                        )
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
                        val = float(v.item())
                        record[k] = val
                        last_record_losses[k] = val

                # Periodic strict Appendix F.1 evaluation (rank 0 only, synced via barrier)
                if self.cfg.eval_interval > 0 and (
                    (step + 1) % self.cfg.eval_interval == 0 or step == iters - 1
                ):
                    t_ev = time.time()
                    if self.is_main:
                        eval_res = self.run_strict_eval()
                        record["eval_normalized_return"] = eval_res["normalized_return"]
                        record["eval_failed_motions"] = float(eval_res["failed_motions"])
                        record["eval_mean_completion"] = eval_res["mean_completion"]
                        print(
                            f"  [Strict Eval @ Iter {step + 1:5d}] "
                            f"norm_ret={eval_res['normalized_return']:.4f} | "
                            f"failed={eval_res['failed_motions']}/{eval_res['total_clips']} | "
                            f"completion={eval_res['mean_completion'] * 100:.1f}% | "
                            f"train_only={record['train_only_s'] / 60.0:.1f}m",
                            flush=True,
                        )
                        if save_root is not None:
                            (save_root / f"eval_per_clip_{step + 1:06d}.json").write_text(
                                json.dumps(eval_res, indent=2), encoding="utf-8"
                            )
                            if eval_res["normalized_return"] > best_eval_return:
                                best_eval_return = eval_res["normalized_return"]
                                self.save_checkpoint(save_root / "best.pt")
                                (save_root / "eval_best.json").write_text(
                                    json.dumps(eval_res, indent=2), encoding="utf-8"
                                )
                    if self.is_distributed:
                        dist.barrier()
                    eval_time_total += time.time() - t_ev

                if (
                    save_root is not None
                    and self.cfg.save_interval > 0
                    and ((step + 1) % self.cfg.save_interval == 0 or step == iters - 1)
                ):
                    self.save_checkpoint(save_root / f"ckpt_{step + 1:06d}.pt")
                    self.save_checkpoint(save_root / "latest.pt")

                if self.is_main:
                    history.append(record)
                    if metrics_file is not None and (
                        (step + 1) % self.cfg.log_interval == 0
                        or "eval_normalized_return" in record
                        or step == iters - 1
                    ):
                        metrics_file.write(json.dumps(record) + "\n")
                        metrics_file.flush()

                    if (step + 1) % self.cfg.log_interval == 0 or step == iters - 1:
                        wm_l = record.get("Loss/state", float("nan"))
                        pol_r = record.get("Policy/reward", float("nan"))
                        val_l = record.get("Policy/value_function", float("nan"))
                        print(
                            f"[Iter {step + 1:5d}/{iters} | "
                            f"train={record['train_only_s']:6.1f}s | total={record['elapsed_s']:6.1f}s] "
                            f"sim_rew={record['sim_reward']:.4f} | "
                            f"wm_loss={wm_l:.4f} | "
                            f"imag_rew={pol_r:.4f} | "
                            f"critic_loss={val_l:.4f}",
                            flush=True,
                        )
        finally:
            if metrics_file is not None:
                metrics_file.close()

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

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.dynamics.load_state_dict(ckpt["dynamics"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.sim_context.load_state_dict(ckpt["sim_context"])
        if self.is_distributed:
            self._broadcast_models()

    def close(self) -> None:
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None
        if self._owns_env:
            self.env.close()
        if self._owns_pg and dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SuperMimic training loop")
    parser.add_argument(
        "--preset",
        choices=["smoke", "gpu-walk", "gpu-lafan1", "gpu-lafan1-ddp", "gpu-lafan1-proprio-ddp"],
        default="smoke",
    )
    parser.add_argument("--motion-file", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    if args.preset == "smoke":
        cfg = SuperMimicTrainCfg(
            max_iterations=20 if args.iterations is None else args.iterations,
            motion_file=args.motion_file,
            device="cpu" if args.device is None else args.device,
            save_dir=args.save_dir,
        )
        if args.num_envs is not None:
            cfg.num_envs = args.num_envs
    else:
        cfg = make_gpu_preset(
            args.preset,
            motion_file=args.motion_file,
            device="cuda:0" if args.device is None else args.device,
            num_envs=args.num_envs,
            max_iterations=args.iterations,
            save_dir=args.save_dir,
        )
        if args.eval_interval is not None:
            cfg.eval_interval = args.eval_interval
        if args.no_compile:
            cfg.use_compile = False

    trainer = SuperMimicTrainer(cfg)
    if args.resume:
        trainer.load_checkpoint(args.resume)
        if trainer.is_main:
            print(f"[INFO] Resumed checkpoint from {args.resume}", flush=True)

    try:
        if args.preset == "smoke":
            before = evaluate_policy_in_sim(
                trainer.env,
                trainer.actor,
                trainer.representation,
                trainer.task_specs,
                num_steps=args.eval_steps,
                history_length=cfg.history_length,
                device=trainer.device,
            )
            print("[Eval before training]", before, flush=True)
            trainer.train()
            after = evaluate_policy_in_sim(
                trainer.env,
                trainer.actor,
                trainer.representation,
                trainer.task_specs,
                num_steps=args.eval_steps,
                history_length=cfg.history_length,
                device=trainer.device,
            )
            print("[Eval after training] ", after, flush=True)
            gap = compare_imagined_vs_simulated(
                trainer.env,
                trainer.wm_env,
                trainer.actor,
                trainer.representation,
                trainer.sim_context,
                trainer.task_specs,
                horizon=8,
                device=trainer.device,
            )
            print("[Imagined vs Sim gap] ", gap, flush=True)
        else:
            if trainer.is_main:
                before = trainer.run_strict_eval()
                summary = {k: v for k, v in before.items() if k != "per_clip"}
                print("[Strict Eval before training]", summary, flush=True)
            if trainer.is_distributed:
                dist.barrier()

            trainer.train()

            if trainer.is_main:
                after = trainer.run_strict_eval()
                summary = {k: v for k, v in after.items() if k != "per_clip"}
                print("[Strict Eval after training] ", summary, flush=True)
                if cfg.save_dir:
                    Path(cfg.save_dir, "eval_final.json").write_text(
                        json.dumps(after, indent=2), encoding="utf-8"
                    )
                gap = compare_imagined_vs_simulated(
                    trainer.env,
                    trainer.wm_env,
                    trainer.actor,
                    trainer.representation,
                    trainer.sim_context,
                    trainer.task_specs,
                    horizon=8,
                    history_length=cfg.history_length,
                    device=trainer.device,
                )
                print("[Imagined vs Sim gap] ", gap, flush=True)
                if cfg.save_dir:
                    Path(cfg.save_dir, "imagined_vs_sim.json").write_text(
                        json.dumps(gap, indent=2), encoding="utf-8"
                    )
            if trainer.is_distributed:
                dist.barrier()
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
