"""Matched Model-Free PPO-Sim baseline on the EXACT same SuperMimic-GenCoord-G1 setup.

Shares SuperMimic's exact motions, observations (proprio H=10 with sensor noise),
rewards, terminations, domain randomization, ReturnSampler, Actor (MultiEncoderAE)
and Critic (256, 128) architectures, and strict Appendix F.1 evaluator — using
BeyondMimic / rsl_rl PPO hyperparameters (normalized critic obs, exact analytical
Gaussian KL adaptive LR, GAE, clipped surrogate & value loss) with a hard wall-clock budget.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization
from torch.distributions import Normal

from actor import MultiEncoderAE, build_mlp
from evaluate import evaluate_clips_strict
from infrastructure.b0 import make_env
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import build_actor_obs_td, make_motion_task
from supermimic.utils.helpers import unpack_obs_dims
from world_model import GenCoordRepresentation


class StochasticPolicyWrapper(nn.Module):
    """Wraps MultiEncoderAE with a learnable diagonal Gaussian std for PPO."""

    def __init__(self, actor: MultiEncoderAE, action_dim: int, init_std: float = 0.5) -> None:
        super().__init__()
        self.actor = actor
        self.std = nn.Parameter(torch.full((action_dim,), init_std))

    def dist(self, obs_td) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs_td)
        std = self.std.clamp(min=0.05, max=2.0).expand_as(mean)
        return Normal(mean, std), mean, std


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled PPO-Sim baseline (BeyondMimic hyperparams)")
    parser.add_argument("--motion-file", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--actor-obs-mode", choices=["proprio", "rep_state"], default="proprio")
    parser.add_argument("--history-length", type=int, default=10)
    parser.add_argument("--max-minutes", type=float, default=90.0)
    parser.add_argument("--eval-every-minutes", type=float, default=15.0)
    parser.add_argument("--save-dir", type=str, default="runs/ppo_sim_proprio")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device
    torch.manual_seed(args.seed)
    if "cuda" in device and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    save_root = Path(args.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)

    env = make_env(
        num_envs=args.num_envs,
        device=device,
        motion_file=args.motion_file,
        play=False,
        sampling_mode="return",
    )
    eval_env = make_env(
        num_envs=40,
        device=device,
        motion_file=args.motion_file,
        play=True,
    )

    try:
        base = env.unwrapped
        obs, _ = env.reset()
        _, num_goals = unpack_obs_dims(obs)
        num_actions = env.num_actions
        sim_context = SimContext.from_env(base)
        sim_ctx_dim = sim_context.output_dim
        default_q = base.scene["robot"].data.default_joint_pos[0].to(device)

        rep = GenCoordRepresentation(
            num_joints=num_actions,
            default_joint_pos=default_q,
            dt=base.step_dt,
            decimation=base.cfg.decimation,
            actor_obs_mode=args.actor_obs_mode,
            num_actions=num_actions,
        ).to(device)
        rep.bind(base, sim_context)

        task_specs = [make_motion_task(rep, num_goals)]
        obs_dim = (
            rep.rep_state_dim + num_actions
            if args.actor_obs_mode == "rep_state"
            else rep.proprio_obs_dim(num_actions)
        )
        actor = MultiEncoderAE(
            obs_dim=obs_dim,
            action_dim=num_actions,
            task_specs=task_specs,
            slot_mix={"motion": 1.0},
            latent_dim=32,
            hidden_dims=(2048, 1024, 512, 256),
            latent_bc_weight=0.0,
            history_length=args.history_length,
        ).to(device)
        policy = StochasticPolicyWrapper(actor, num_actions, init_std=0.5).to(device)

        critic_in_dim = rep.rep_state_dim + num_goals + sim_ctx_dim
        critic_norm = EmpiricalNormalization(shape=[critic_in_dim]).to(device)
        critic = build_mlp(critic_in_dim, (256, 128), output_dim=1).to(device)

        # BeyondMimic / rsl_rl PPO hyperparameters (mjlab rl_cfg.py / Paper §4.1)
        lr = 1.0e-3
        optimizer = torch.optim.Adam(
            list(policy.parameters()) + list(critic.parameters()), lr=lr
        )
        num_steps = 24
        gamma = 0.99
        lam = 0.95
        clip_param = 0.2
        entropy_coef = 0.005
        value_loss_coef = 1.0
        epochs = 5
        num_mb = 4
        desired_kl = 0.01

        motion_cmd = base.command_manager.get_term("motion")
        motion = motion_cmd.motion
        reward_mgr = base.reward_manager
        dt = base.step_dt if base.cfg.scale_rewards_by_dt else 1.0
        max_step_reward = dt * sum(
            reward_mgr.get_term_cfg(name).weight
            for name in reward_mgr.active_terms
            if reward_mgr.get_term_cfg(name).weight > 0.0
        )
        sampler = ReturnSampler(
            cfg=ReturnSamplerCfg(),
            bin_count=motion_cmd.bin_count,
            frame_count=motion.time_step_total,
            num_envs=args.num_envs,
            max_step_reward=max_step_reward,
            device=device,
        )

        # Initial strict eval
        init_eval = evaluate_clips_strict(
            eval_env, actor, rep, task_specs,
            history_length=args.history_length, device=device,
        )
        print(
            f"[PPO Strict Eval @ 0.0m] norm_ret={init_eval['normalized_return']:.4f} | "
            f"failed={init_eval['failed_motions']}/{init_eval['total_clips']} | "
            f"completion={init_eval['mean_completion'] * 100:.1f}%",
            flush=True,
        )

        metrics_f = (save_root / "metrics.jsonl").open("a", encoding="utf-8")
        metrics_f.write(
            json.dumps(
                {
                    "iter": 0,
                    "train_only_s": 0.0,
                    "eval_normalized_return": init_eval["normalized_return"],
                    "eval_failed_motions": init_eval["failed_motions"],
                    "eval_mean_completion": init_eval["mean_completion"],
                }
            )
            + "\n"
        )
        metrics_f.flush()

        # Reset training env & seed history
        obs, _ = env.reset()
        sim_hist: torch.Tensor | None = None
        if args.history_length > 1:
            seed_s = rep.add_proprio_noise(obs["actor"].to(device))
            sim_hist = seed_s.unsqueeze(1).repeat(1, args.history_length, 1)

        def build_obs_pair(curr_obs):
            cs = curr_obs["full_state"].to(device).clone()
            sa = curr_obs["actor"].to(device).clone()
            mt = motion_cmd.time_steps.to(device).clone()
            rs = rep.represent(cs)
            ax = rep.extract_aux_state(cs)
            sc = sim_context.read(base).to(device).clone()
            sensor = rep.compute_actor_sensor(rs, sa, noisy=True)
            hist = sensor.unsqueeze(1) if args.history_length == 1 else sim_hist
            goals = {ts.name: ts.extract_training_goal(motion, mt, ax) for ts in task_specs}
            actor_td = build_actor_obs_td(goals, hist)
            critic_goal = rep.compute_goal(motion, mt, ax, "robot")
            critic_obs = torch.cat([rs, critic_goal, sc], dim=-1)
            return actor_td, critic_obs, mt

        train_only_s = 0.0
        next_eval_s = args.eval_every_minutes * 60.0
        max_train_s = args.max_minutes * 60.0
        it = 0
        best_ret = init_eval["normalized_return"]

        try:
            while train_only_s < max_train_s:
                t0 = time.time()
                it += 1

                buf_hist = []
                buf_goal = []
                buf_critic = []
                buf_act = []
                buf_logp = []
                buf_mu = []
                buf_std = []
                buf_val = []
                buf_rew = []
                buf_done = []
                buf_timeout = []

                with torch.no_grad():
                    actor.eval()
                    critic_norm.eval()
                    for _ in range(num_steps):
                        actor_td, critic_obs, mt_before = build_obs_pair(obs)

                        dist_a, mu_a, std_a = policy.dist(actor_td)
                        act = dist_a.sample()
                        logp = dist_a.log_prob(act).sum(-1)
                        val = critic(critic_norm(critic_obs)).squeeze(-1)

                        next_obs, rew, dones, extras = env.step(act)
                        rew = rew.to(device)
                        dones_b = dones.to(device).bool()
                        timeouts = extras.get(
                            "time_outs", torch.zeros_like(dones_b)
                        ).to(device=device, dtype=torch.bool)
                        terminated = dones_b & ~timeouts

                        clip_end = base.termination_manager.get_term("motion_end").to(device, torch.bool)
                        weights = sampler.record(
                            mt_before, rew, terminated, clip_end, timeouts & ~clip_end
                        )
                        if weights is not None:
                            motion_cmd.set_sampling_distribution(weights)

                        if args.history_length > 1 and sim_hist is not None:
                            next_s = rep.add_proprio_noise(next_obs["actor"].to(device))
                            shifted = torch.cat([sim_hist[:, 1:], next_s.unsqueeze(1)], dim=1)
                            sim_hist = torch.where(dones_b.view(-1, 1, 1), next_s.unsqueeze(1), shifted)

                        buf_hist.append(actor_td["history"])
                        buf_goal.append(actor_td["goal_motion"])
                        buf_critic.append(critic_obs)
                        buf_act.append(act)
                        buf_logp.append(logp)
                        buf_mu.append(mu_a)
                        buf_std.append(std_a)
                        buf_val.append(val)
                        buf_rew.append(rew)
                        buf_done.append(terminated.float())
                        buf_timeout.append(timeouts.float())
                        obs = next_obs

                    _, last_critic_obs, _ = build_obs_pair(obs)
                    critic_norm.eval()
                    last_val = critic(critic_norm(last_critic_obs)).squeeze(-1)

                T_s, N = num_steps, args.num_envs
                rews = torch.stack(buf_rew)
                vals = torch.stack(buf_val)
                dones_t = torch.stack(buf_done)
                timeouts_t = torch.stack(buf_timeout)
                rews_boot = rews + gamma * vals * timeouts_t
                adv = torch.zeros_like(rews)
                gae = torch.zeros(N, device=device)
                next_v = last_val
                for t in reversed(range(T_s)):
                    not_done = 1.0 - torch.maximum(dones_t[t], timeouts_t[t])
                    delta = rews_boot[t] + gamma * next_v * not_done - vals[t]
                    gae = delta + gamma * lam * not_done * gae
                    adv[t] = gae
                    next_v = vals[t]
                returns = adv + vals

                f_hist = torch.stack(buf_hist).flatten(0, 1)
                f_goal = torch.stack(buf_goal).flatten(0, 1)
                f_crit = critic_norm(torch.stack(buf_critic).flatten(0, 1)).detach()
                f_act = torch.stack(buf_act).flatten(0, 1)
                f_logp = torch.stack(buf_logp).flatten(0, 1)
                f_mu = torch.stack(buf_mu).flatten(0, 1)
                f_std = torch.stack(buf_std).flatten(0, 1)
                f_val = vals.flatten(0, 1)
                f_ret = returns.flatten(0, 1)
                f_adv = adv.flatten(0, 1)
                f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

                total_samples = T_s * N
                mb_size = total_samples // num_mb

                actor.eval()
                kl_mean = 0.0
                v_loss_mean = 0.0
                for _ in range(epochs):
                    perm = torch.randperm(total_samples, device=device)
                    for mb in range(num_mb):
                        idx = perm[mb * mb_size : (mb + 1) * mb_size]
                        td_mb = build_actor_obs_td({"motion": f_goal[idx]}, f_hist[idx])
                        d_mb, mu_new, std_new = policy.dist(td_mb)
                        new_logp = d_mb.log_prob(f_act[idx]).sum(-1)
                        entropy = d_mb.entropy().sum(-1).mean()

                        # Exact analytical diagonal Gaussian KL (matching rsl_rl)
                        with torch.no_grad():
                            kl = torch.sum(
                                torch.log(std_new / f_std[idx] + 1e-5)
                                + (f_std[idx].pow(2) + (f_mu[idx] - mu_new).pow(2))
                                / (2.0 * std_new.pow(2))
                                - 0.5,
                                dim=-1,
                            ).mean().item()
                            if kl > desired_kl * 2.0:
                                lr = max(1e-5, lr / 1.5)
                            elif kl < desired_kl / 2.0 and kl > 0.0:
                                lr = min(1e-2, lr * 1.5)
                            for pg in optimizer.param_groups:
                                pg["lr"] = lr
                            kl_mean += kl / (epochs * num_mb)

                        ratio = (new_logp - f_logp[idx]).exp()
                        surr1 = -f_adv[idx] * ratio
                        surr2 = -f_adv[idx] * ratio.clamp(1.0 - clip_param, 1.0 + clip_param)
                        surr_loss = torch.maximum(surr1, surr2).mean()

                        v_pred = critic(f_crit[idx]).squeeze(-1)
                        v_clipped = f_val[idx] + (v_pred - f_val[idx]).clamp(-clip_param, clip_param)
                        v_loss = torch.maximum(
                            (v_pred - f_ret[idx]).pow(2),
                            (v_clipped - f_ret[idx]).pow(2),
                        ).mean()

                        loss = surr_loss + value_loss_coef * v_loss - entropy_coef * entropy
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(
                            list(policy.parameters()) + list(critic.parameters()), 1.0
                        )
                        optimizer.step()
                        v_loss_mean += v_loss.item() / (epochs * num_mb)

                # Update normalizers ONCE AFTER PPO epochs on the collected batch
                # so rollout (f_mu, f_logp) and minibatch (mu_new, new_logp) share
                # identical normalizer stats (zero artificial KL drift).
                with torch.no_grad():
                    actor.train()
                    actor.update_normalization(build_actor_obs_td({"motion": f_goal}, f_hist))
                    actor.eval()
                    critic_norm.train()
                    critic_norm.update(torch.stack(buf_critic).flatten(0, 1))
                    critic_norm.eval()

                train_only_s += time.time() - t0

                if it % 20 == 0:
                    mean_std = policy.std.clamp(min=0.05, max=2.0).mean().item()
                    print(
                        f"[PPO Iter {it:4d} | train={train_only_s / 60.0:5.1f}m] "
                        f"sim_rew={rews.mean().item():.4f} | v_loss={v_loss_mean:.4f} | "
                        f"kl={kl_mean:.4f} | std={mean_std:.3f} | lr={lr:.2e}",
                        flush=True,
                    )

                if train_only_s >= next_eval_s or train_only_s >= max_train_s:
                    ev = evaluate_clips_strict(
                        eval_env, actor, rep, task_specs,
                        history_length=args.history_length, device=device,
                    )
                    print(
                        f"  [PPO Strict Eval @ {train_only_s / 60.0:5.1f}m (Iter {it})] "
                        f"norm_ret={ev['normalized_return']:.4f} | "
                        f"failed={ev['failed_motions']}/{ev['total_clips']} | "
                        f"completion={ev['mean_completion'] * 100:.1f}%",
                        flush=True,
                    )
                    rec = {
                        "iter": it,
                        "train_only_s": train_only_s,
                        "sim_reward": float(rews.mean().item()),
                        "eval_normalized_return": ev["normalized_return"],
                        "eval_failed_motions": ev["failed_motions"],
                        "eval_mean_completion": ev["mean_completion"],
                    }
                    metrics_f.write(json.dumps(rec) + "\n")
                    metrics_f.flush()
                    if ev["normalized_return"] > best_ret:
                        best_ret = ev["normalized_return"]
                        (save_root / "eval_best.json").write_text(
                            json.dumps(ev, indent=2), encoding="utf-8"
                        )
                        torch.save(actor.state_dict(), save_root / "best_actor.pt")
                    next_eval_s += args.eval_every_minutes * 60.0

            final_ev = evaluate_clips_strict(
                eval_env, actor, rep, task_specs,
                history_length=args.history_length, device=device,
            )
            (save_root / "eval_final.json").write_text(
                json.dumps(final_ev, indent=2), encoding="utf-8"
            )
            print(
                f"[PPO Final @ {train_only_s / 60.0:.1f}m] "
                f"norm_ret={final_ev['normalized_return']:.4f} | "
                f"failed={final_ev['failed_motions']}/{final_ev['total_clips']} | "
                f"completion={final_ev['mean_completion'] * 100:.1f}%",
                flush=True,
            )
        finally:
            metrics_f.close()
    finally:
        eval_env.close()
        env.close()


if __name__ == "__main__":
    main()
