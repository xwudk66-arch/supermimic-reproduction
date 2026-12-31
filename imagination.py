"""B6: Differentiable World Model Imagination Environment (WorldModelEnv + sample_start)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
from supermimic.utils.tracking_reward import tracking_reward

if TYPE_CHECKING:
    from replay_buffer import ReplayBuffer
    from world_model import Dynamics, GenCoordRepresentation


def sample_start(
    buffer: ReplayBuffer, history_length: int, batch_size: int
) -> TensorDict:
    """Sample starting states for ``WorldModelEnv.reset``.

    - ``history_length == 1``: calls ``buffer.sample(1, batch_size)`` and squeezes time dim.
    - ``history_length > 1``: calls ``buffer.sample_causal(history_length, batch_size)``,
      takes the newest frame as the start state, and attaches ``sensor_window`` and ``pad_mask``.
    """
    if history_length == 1:
        return buffer.sample(1, batch_size).squeeze(1)
    window, padded = buffer.sample_causal(history_length, batch_size)
    return (
        window[:, -1]
        .set("sensor_window", window["actor_obs"])
        .set("pad_mask", padded)
    )


class WorldModelEnv:
    """Differentiable imagination environment backed by learned Dynamics + analytic heads."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        env: Any,
        task_specs: list[TaskSpec],
        history_length: int = 1,
        termination_softness: float = 0.05,
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.task_specs = list(task_specs)
        self.history_length = history_length

        unwrapped = env.unwrapped
        manager = unwrapped.reward_manager
        rewards = {name: manager.get_term_cfg(name) for name in manager.active_terms}
        dt = unwrapped.step_dt if unwrapped.cfg.scale_rewards_by_dt else 1.0
        limits = unwrapped.scene["robot"].data.soft_joint_pos_limits[0]
        self._reward = functools.partial(tracking_reward, rewards, limits, dt)
        self.max_step_reward = dt * sum(
            term.weight for term in rewards.values() if term.weight > 0.0
        )

        motion_cmd = unwrapped.command_manager.get_term("motion")
        self.motion = motion_cmd.motion
        self._anchor_index = motion_cmd.motion_anchor_body_index

        if termination_softness <= 0.0:
            raise ValueError(
                f"termination_softness must be positive, got {termination_softness}"
            )
        terms = env.cfg.terminations
        self._termination_softness = termination_softness
        self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
        self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

    def reset(self, batch: TensorDict) -> TensorDict:
        """Reset imagined states, reference goals, and sensor history to replay starts ``batch``."""
        full_states = batch["state"]
        self.aux_state = self.representation.extract_aux_state(full_states).detach()
        self.rep_state = self.representation.represent(full_states).detach()
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        self.sim_ctx = batch["sim_ctx"]
        self.motion_times = batch["motion_time"]
        self._update_goal()
        if self.history_length > 1:
            self._past_sensors = self._warmstart_past_sensors(batch)
        self._latest_sensor = self._synth_sensor()
        return self.get_observations()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        """Advance one differentiable imagined step.

        Termination probability and reward score the post-step predicted state against
        the pre-step reference frame (matching simulator semantics), then advance the clock.
        """
        self.aux_state, self.rep_state = self.dynamics(
            self.rep_state, actions, self.aux_state, self.sim_ctx
        )
        self.joint_state = self.representation.joint_state(self.rep_state)
        term_prob = self._compute_term_prob(self.aux_state, *self._ref_body_state[:2])
        rewards = self._reward(
            self.aux_state,
            self.representation.world_frame_bodies(self.aux_state, self.rep_state),
            self._ref_body_state,
            self.joint_state,
            actions,
            self.last_actions,
        )
        self.last_actions = actions

        self._compute_commands()

        if self.history_length > 1:
            self._past_sensors = torch.cat(
                [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
            )
        self._latest_sensor = self._synth_sensor()

        return self.get_observations(), rewards, term_prob

    def _synth_sensor(self) -> torch.Tensor:
        return self.representation.synth_actor_sensor(
            self.rep_state, self.joint_state, self.last_actions, self.sim_ctx, noisy=True
        )

    def get_observations(self) -> TensorDict:
        history = self._latest_sensor.unsqueeze(1)
        if self.history_length > 1:
            history = torch.cat([self._past_sensors, history], dim=1)
        critic = torch.cat([self.rep_state, self._critic_goal, self.sim_ctx], dim=-1)
        return build_actor_obs_td(self._task_goal_obs, history, critic)

    def _compute_term_prob(
        self,
        aux_state: torch.Tensor,
        ref_body_pos_w: torch.Tensor,
        ref_body_quat_w: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable soft termination probability from height & tilt thresholds."""
        anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
        anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
        root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]

        height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
        # Gravity z-component in body frame for unit quaternion (w, x, y, z) is 2(x^2 + y^2) - 1.
        ref_gravity_z = 2.0 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
        root_gravity_z = 2.0 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
        tilt_error = (ref_gravity_z - root_gravity_z).abs()

        normalized_error = torch.maximum(
            height_error / self._anchor_pos_threshold,
            tilt_error / self._anchor_ori_threshold,
        )
        return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

    def _compute_commands(self) -> None:
        """Advance reference clip by 1 frame, clamping at clip boundaries, and refresh goals."""
        next_motion_times = self.motion_times + 1
        ends = self.motion.motion_ends
        pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
        at_end = ends[pos] == next_motion_times
        self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
        self._update_goal()

    def _update_goal(self) -> None:
        self._ref_body_state = self.motion.body_state(self.motion_times)
        args = (self.motion, self.motion_times, self.aux_state)
        self._critic_goal = self.representation.compute_goal(*args, "robot")
        self._task_goal_obs = {
            ts.name: ts.extract_training_goal(*args) for ts in self.task_specs
        }

    def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
        """Noise predecessor history; clamp-padded leading slots share oldest real frame's noise."""
        noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
        pad = batch["pad_mask"][:, :-1]
        first_real = (~pad).int().argmax(dim=1)
        shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
        return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)
