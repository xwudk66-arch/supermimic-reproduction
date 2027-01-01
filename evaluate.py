"""B10: Deterministic Simulator Evaluation and Imagined-vs-Simulated Diagnostics."""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict

from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td


@torch.no_grad()
def evaluate_policy_in_sim(
    env: Any,
    actor: torch.nn.Module,
    representation: Any,
    task_specs: list[TaskSpec],
    num_steps: int,
    *,
    history_length: int = 1,
    device: str = "cpu",
) -> dict[str, float]:
    """Evaluate a deterministic policy in real MuJoCo (no action or sensor noise).

    Reports undiscounted normalized return (divided by ``num_steps * max_step_reward``),
    average steps survived before first failure, and early failure rate.
    """
    was_training = actor.training
    actor.eval()

    base = env.unwrapped
    motion_cmd = base.command_manager.get_term("motion")
    motion = motion_cmd.motion
    reward_mgr = base.reward_manager
    dt = base.step_dt if base.cfg.scale_rewards_by_dt else 1.0
    max_step_reward = dt * sum(
        reward_mgr.get_term_cfg(name).weight
        for name in reward_mgr.active_terms
        if reward_mgr.get_term_cfg(name).weight > 0.0
    )

    obs, _ = env.reset()
    num_envs = env.num_envs
    sim_history: torch.Tensor | None = None
    if history_length > 1:
        sim_history = (
            obs["actor"].to(device).unsqueeze(1).repeat(1, history_length, 1)
        )

    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
    survived_steps = torch.zeros(num_envs, dtype=torch.float32, device=device)
    total_return = torch.zeros(num_envs, dtype=torch.float32, device=device)

    for _ in range(num_steps):
        curr_states = obs["full_state"].to(device).clone()
        sim_actor_obs = obs["actor"].to(device).clone()
        motion_times = motion_cmd.time_steps.to(device).clone()

        rep_state = representation.represent(curr_states)
        aux_state = representation.extract_aux_state(curr_states)
        sensor = representation.compute_actor_sensor(
            rep_state, sim_actor_obs, noisy=False
        )
        history = (
            sensor.unsqueeze(1) if history_length == 1 else sim_history
        )
        goals = {
            ts.name: ts.extract_training_goal(motion, motion_times, aux_state)
            for ts in task_specs
        }
        actor_td = build_actor_obs_td(goals, history)
        actions = actor(actor_td)

        obs, rewards, dones, extras = env.step(actions)
        rewards = rewards.to(device)
        truncated = extras.get(
            "time_outs", torch.zeros(num_envs, dtype=torch.bool, device=device)
        ).to(device=device, dtype=torch.bool)
        terminated = dones.to(device).bool() & ~truncated

        # Accumulate return and survival only while the initial episode is still alive.
        total_return += torch.where(alive, rewards, torch.zeros_like(rewards))
        survived_steps += alive.float()
        failed |= alive & terminated
        alive &= ~dones.to(device).bool()

        if history_length > 1 and sim_history is not None:
            next_sensor = obs["actor"].to(device)
            shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
            reset_mask = dones.to(device).bool().view(-1, 1, 1)
            sim_history = torch.where(reset_mask, next_sensor.unsqueeze(1), shifted)

    if was_training:
        actor.train()

    max_possible = max(num_steps * max_step_reward, 1e-8)
    return {
        "normalized_return": float((total_return / max_possible).mean().item()),
        "raw_return": float(total_return.mean().item()),
        "mean_steps_survived": float(survived_steps.mean().item()),
        "early_failure_rate": float(failed.float().mean().item()),
    }


@torch.no_grad()
def compare_imagined_vs_simulated(
    env: Any,
    wm_env: Any,
    actor: torch.nn.Module,
    representation: Any,
    sim_context: Any,
    task_specs: list[TaskSpec],
    *,
    horizon: int = 8,
    history_length: int = 1,
    device: str = "cpu",
) -> dict[str, float]:
    """Compare undiscounted return and predicted state error on matched starts.

    Detects model exploitation: if imagined return climbs while simulated return stays
    low or diverges, the policy is exploiting inaccuracies in the learned dynamics.
    """
    was_training = actor.training
    actor.eval()
    wm_env.dynamics.eval()

    base = env.unwrapped
    motion_cmd = base.command_manager.get_term("motion")
    motion = motion_cmd.motion

    obs, _ = env.reset()
    start_state = obs["full_state"].to(device).clone()
    start_prev_action = base.action_manager.action.to(device).clone()
    start_motion_time = motion_cmd.time_steps.to(device).clone()
    start_sim_ctx = sim_context.read(base).to(device).clone()
    start_actor_obs = obs["actor"].to(device).clone()

    # 1) Roll out deterministic actor in real MuJoCo simulator.
    sim_return = torch.zeros(env.num_envs, device=device)
    sim_rep_states: list[torch.Tensor] = []
    sim_obs = obs
    sim_history: torch.Tensor | None = (
        start_actor_obs.unsqueeze(1).repeat(1, history_length, 1)
        if history_length > 1
        else None
    )
    for _ in range(horizon):
        cs = sim_obs["full_state"].to(device).clone()
        sa = sim_obs["actor"].to(device).clone()
        mt = motion_cmd.time_steps.to(device).clone()
        rs = representation.represent(cs)
        ax = representation.extract_aux_state(cs)
        sensor = representation.compute_actor_sensor(rs, sa, noisy=False)
        hist = sensor.unsqueeze(1) if history_length == 1 else sim_history
        goals = {
            ts.name: ts.extract_training_goal(motion, mt, ax) for ts in task_specs
        }
        a = actor(build_actor_obs_td(goals, hist))
        sim_obs, rew, dones, _ = env.step(a)
        sim_return += rew.to(device)
        sim_rep_states.append(representation.represent(sim_obs["full_state"].to(device)))
        if history_length > 1 and sim_history is not None:
            next_sensor = sim_obs["actor"].to(device)
            shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
            reset_mask = dones.to(device).bool().view(-1, 1, 1)
            sim_history = torch.where(reset_mask, next_sensor.unsqueeze(1), shifted)

    # 2) Roll out the SAME deterministic actor in WorldModelEnv from the EXACT same start.
    start_fields: dict[str, torch.Tensor] = {
        "state": start_state,
        "prev_action": start_prev_action,
        "motion_time": start_motion_time,
        "sim_ctx": start_sim_ctx,
        "actor_obs": start_actor_obs,
    }
    if history_length > 1:
        start_fields["sensor_window"] = start_actor_obs.unsqueeze(1).repeat(
            1, history_length, 1
        )
        pad = torch.ones(env.num_envs, history_length, dtype=torch.bool, device=device)
        pad[:, -1] = False
        start_fields["pad_mask"] = pad
    start_batch = TensorDict(start_fields, batch_size=[env.num_envs])
    wm_obs = wm_env.reset(start_batch)
    imag_return = torch.zeros(env.num_envs, device=device)
    imag_rep_states: list[torch.Tensor] = []
    for _ in range(horizon):
        a = actor(wm_obs)
        wm_obs, rew, _ = wm_env.step(a)
        imag_return += rew.to(device)
        imag_rep_states.append(wm_env.rep_state.clone())

    if was_training:
        actor.train()

    sim_r = float(sim_return.mean().item())
    imag_r = float(imag_return.mean().item())
    state_mse = float(
        (torch.stack(imag_rep_states) - torch.stack(sim_rep_states))
        .pow(2)
        .mean()
        .item()
    )
    return {
        "sim_return": sim_r,
        "imagined_return": imag_r,
        "return_gap": abs(imag_r - sim_r),
        "state_mse": state_mse,
    }


@torch.no_grad()
def evaluate_clips_strict(
    env: Any,
    actor: torch.nn.Module,
    representation: Any,
    task_specs: list[TaskSpec],
    *,
    history_length: int = 1,
    device: str = "cpu",
    max_steps_per_clip: int | None = None,
) -> dict[str, Any]:
    """Strict Paper Appendix F.1 full-clip deterministic benchmark.

    ``env`` must be built with ``play=True`` (friction=1.0, zero DR, zero pose/vel
    noise, ``episode_length_s=1e9``). Every clip in ``motion`` is evaluated once from
    its exact frame 0 until either ``motion_end`` (success) or training termination
    (``anchor_pos`` / ``anchor_ori`` -> failed).
    """
    was_training = actor.training
    actor.eval()

    base = env.unwrapped
    motion_cmd = base.command_manager.get_term("motion")
    motion = motion_cmd.motion
    reward_mgr = base.reward_manager
    dt = base.step_dt if base.cfg.scale_rewards_by_dt else 1.0
    max_step_reward = dt * sum(
        reward_mgr.get_term_cfg(name).weight
        for name in reward_mgr.active_terms
        if reward_mgr.get_term_cfg(name).weight > 0.0
    )

    ends = motion.motion_ends.to(device)
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    lengths = ends - starts
    num_clips = int(ends.numel())
    num_envs = env.num_envs

    per_clip_norm_ret: list[float] = []
    per_clip_failed: list[bool] = []
    per_clip_completion: list[float] = []
    per_clip_details: list[dict[str, Any]] = []
    motion_names = getattr(motion, "motion_names", [f"clip_{i}" for i in range(num_clips)])

    for batch_start in range(0, num_clips, num_envs):
        batch_end = min(batch_start + num_envs, num_clips)
        k = batch_end - batch_start

        batch_starts = starts[batch_start:batch_end]
        batch_lengths = lengths[batch_start:batch_end]
        # Pad remaining env slots with clip 0 so all envs stay valid during stepping.
        if k < num_envs:
            pad_frames = starts[0].expand(num_envs - k)
            init_frames = torch.cat([batch_starts, pad_frames], dim=0)
        else:
            init_frames = batch_starts

        env.reset()
        all_ids = torch.arange(num_envs, device=device)
        motion_cmd.set_time_steps(all_ids, init_frames)
        motion_cmd._write_reference_state_to_sim(
            all_ids,
            motion_cmd.body_pos_w[all_ids, 0].clone(),
            motion_cmd.body_quat_w[all_ids, 0].clone(),
            motion_cmd.body_lin_vel_w[all_ids, 0].clone(),
            motion_cmd.body_ang_vel_w[all_ids, 0].clone(),
            motion_cmd.joint_pos[all_ids].clone(),
            motion_cmd.joint_vel[all_ids].clone(),
        )
        base.sim.forward()
        motion_cmd.update_relative_body_poses()
        base.action_manager.reset(all_ids)
        obs = base.observation_manager.compute()

        sim_history: torch.Tensor | None = None
        if history_length > 1:
            sim_history = (
                obs["actor"].to(device).unsqueeze(1).repeat(1, history_length, 1)
            )

        clip_max_steps = (batch_lengths - 1).clamp(min=1)
        if max_steps_per_clip is not None:
            clip_max_steps = clip_max_steps.clamp(max=max_steps_per_clip)
        horizon = int(clip_max_steps.max().item())

        alive = torch.zeros(num_envs, dtype=torch.bool, device=device)
        alive[:k] = True
        failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        survived = torch.zeros(num_envs, dtype=torch.float32, device=device)
        total_return = torch.zeros(num_envs, dtype=torch.float32, device=device)

        for _ in range(horizon):
            if not alive[:k].any():
                break
            curr_states = obs["full_state"].to(device).clone()
            sim_actor_obs = obs["actor"].to(device).clone()
            motion_times = motion_cmd.time_steps.to(device).clone()

            rep_state = representation.represent(curr_states)
            aux_state = representation.extract_aux_state(curr_states)
            sensor = representation.compute_actor_sensor(
                rep_state, sim_actor_obs, noisy=False
            )
            history = sensor.unsqueeze(1) if history_length == 1 else sim_history
            goals = {
                ts.name: ts.extract_training_goal(motion, motion_times, aux_state)
                for ts in task_specs
            }
            actions = actor(build_actor_obs_td(goals, history))
            obs, rewards, dones, extras = env.step(actions)

            rewards = rewards.to(device)
            truncated = extras.get(
                "time_outs", torch.zeros(num_envs, dtype=torch.bool, device=device)
            ).to(device=device, dtype=torch.bool)
            terminated = dones.to(device).bool() & ~truncated

            total_return += torch.where(alive, rewards, torch.zeros_like(rewards))
            survived += alive.float()
            failed |= alive & terminated
            alive &= ~dones.to(device).bool()

            if history_length > 1 and sim_history is not None:
                next_sensor = obs["actor"].to(device)
                shifted = torch.cat(
                    [sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1
                )
                reset_mask = dones.to(device).bool().view(-1, 1, 1)
                sim_history = torch.where(reset_mask, next_sensor.unsqueeze(1), shifted)

        for i in range(k):
            clip_idx = batch_start + i
            denom = max(float(clip_max_steps[i].item()) * max_step_reward, 1e-8)
            nr = float(total_return[i].item()) / denom
            fl = bool(failed[i].item())
            comp = min(float(survived[i].item()) / float(clip_max_steps[i].item()), 1.0)
            per_clip_norm_ret.append(nr)
            per_clip_failed.append(fl)
            per_clip_completion.append(comp)
            per_clip_details.append(
                {
                    "name": str(motion_names[clip_idx]) if clip_idx < len(motion_names) else f"clip_{clip_idx}",
                    "normalized_return": nr,
                    "failed": fl,
                    "completion": comp,
                    "frames": int(batch_lengths[i].item()),
                }
            )

    if was_training:
        actor.train()

    failed_count = sum(per_clip_failed)
    return {
        "normalized_return": sum(per_clip_norm_ret) / max(num_clips, 1),
        "failed_motions": failed_count,
        "total_clips": num_clips,
        "failure_rate": failed_count / max(num_clips, 1),
        "mean_completion": sum(per_clip_completion) / max(num_clips, 1),
        "min_clip_return": min(per_clip_norm_ret) if per_clip_norm_ret else 0.0,
        "max_clip_return": max(per_clip_norm_ret) if per_clip_norm_ret else 0.0,
        "per_clip": per_clip_details,
    }
