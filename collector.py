"""B3 learner workspace: Policy Data Collector connecting B2 Actor, MuJoCo Env, and B1 ReplayBuffer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from replay_buffer import FieldSpec, ReplayBuffer
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

if TYPE_CHECKING:
    from actor import MultiEncoderAE


def build_buffer_schema(
    full_state_dim: int,
    num_actions: int,
    sim_ctx_dim: int,
    *,
    actor_obs_mode: str = "rep_state",
    history_length: int = 1,
    proprio_obs_dim: int | None = None,
) -> dict[str, FieldSpec]:
    """Build the ReplayBuffer field schema matching official ``SuperMimicRunner._buffer_schema``."""
    if actor_obs_mode == "proprio" and history_length > 1 and proprio_obs_dim is None:
        raise ValueError
    output = {}
    output["state"] = FieldSpec(full_state_dim)
    output["action"] = FieldSpec(num_actions)
    output["prev_action"] = FieldSpec(num_actions)
    output["motion_time"] = FieldSpec(dtype=torch.long)
    output["terminated"] = FieldSpec(dtype=torch.bool)
    output["truncated"] = FieldSpec(dtype=torch.bool)
    output["sim_ctx"] = FieldSpec(sim_ctx_dim)
    if actor_obs_mode == "proprio" and history_length > 1:
        output["actor_obs"] = FieldSpec(proprio_obs_dim)
    return output
        

class DataCollector:
    """Rolls out the current actor in a vectorized physics env and stores transitions in ReplayBuffer."""

    def __init__(
        self,
        env: Any,
        actor: MultiEncoderAE,
        replay_buffer: ReplayBuffer,
        representation: Any,
        sim_context: Any,
        task_specs: list[TaskSpec],
        *,
        history_length: int = 1,
        action_noise_std: float = 0.1,
        device: str = "cpu",
    ) -> None:
        if history_length > 1 and representation.actor_obs_mode != "proprio" or action_noise_std < 0.0:
            raise ValueError
        self.env = env
        self.actor = actor
        self.replay_buffer = replay_buffer
        self.representation = representation
        self.sim_context = sim_context
        self.task_specs = list(task_specs)
        self.history_length = history_length
        self.action_noise_std = action_noise_std
        self.device = device
        self.action_manager = env.unwrapped.action_manager
        self.motion_cmd = env.unwrapped.command_manager.get_term("motion")
        self.motion = self.motion_cmd.motion
        self._sim_history: torch.Tensor | None = None
        self._pending_actor_inputs: list[TensorDict] = []

    @property
    def stores_actor_obs(self) -> bool:
        """Whether ``actor_obs`` should be written into the replay buffer."""
        if self.representation.actor_obs_mode == "proprio" and self.history_length > 1:
            return True
        else:
            return False

    def seed_history(self, actor_obs: torch.Tensor) -> None:
        """Initialize the real-sim observation history ring after ``env.reset()``."""
        if self.history_length == 1:
            self._sim_history = None
        else:
            seed = self.representation.add_proprio_noise(actor_obs.to(self.device))
            self._sim_history = seed.unsqueeze(dim=1).repeat(1, self.history_length, 1)
        return None

    def collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
        """Return ``(E, H, obs_dim)`` history window for the current actor step."""
        if self.history_length == 1:
            return sensor.unsqueeze(1)
        else:
            return self._sim_history

    def advance_history(
        self, next_actor_obs: torch.Tensor, dones: torch.Tensor
    ) -> None:
        """Shift the history ring by one step; reset rows repeat their single noised frame."""
        if self.history_length == 1:
            return
        if self._sim_history is not None:
            next_sensor = self.representation.add_proprio_noise(next_actor_obs.to(self.device))
            shifted = torch.roll(self._sim_history, -1, dims=1)
            shifted[:, -1, :] = next_sensor
            reset_mask = dones.to(self.device).bool()[:, None, None]
            self._sim_history = torch.where(reset_mask, next_sensor.unsqueeze(1), shifted)
        return

    def reset(self) -> TensorDict:
        """Reset the vectorized env, clear pending queues, and seed the history ring."""
        self._pending_actor_inputs.clear()
        obs, _ = self.env.reset()
        self.seed_history(obs["actor"])
        return obs

    def build_actor_obs(
        self,
        curr_states: torch.Tensor,
        sim_actor_obs: torch.Tensor,
        motion_times: torch.Tensor,
    ) -> TensorDict:
        """Build the Actor input TensorDict (``history`` + ``goal_<name>``) for the current step."""
        rep_state = self.representation.represent(curr_states)
        aux_state = self.representation.extract_aux_state(curr_states)
        sensor = self.representation.compute_actor_sensor(rep_state, sim_actor_obs, noisy=True)
        goals = {}
        for ts in self.task_specs:
            goals[ts.name] = ts.extract_training_goal(self.motion, motion_times, aux_state)
        history = self.collection_history(sensor)
        return build_actor_obs_td(goals, history)


    def collect_step(self) -> dict[str, torch.Tensor]:
        """Run one parallel env step, insert transition into replay buffer, advance history, and flush norms."""
        with torch.inference_mode():
            obs = self.env.get_observations()
            curr_states = obs["full_state"].to(self.device).clone()
            sim_actor_obs = obs["actor"].to(self.device).clone()
            motion_times = self.motion_cmd.time_steps.to(self.device).clone()
            prev_action = self.action_manager.action.to(self.device).clone()
            sim_ctx = self.sim_context.read(self.env.unwrapped).to(self.device).clone()

            actor_td = self.build_actor_obs(curr_states, sim_actor_obs, motion_times)
            raw_actions = self.actor(actor_td)
            if self.action_noise_std > 0.0:
                executed_actions = (
                    raw_actions + torch.randn_like(raw_actions) * self.action_noise_std
                )
            else:
                executed_actions = raw_actions
            executed_actions = executed_actions.detach().clone()

            next_obs, rewards, dones, extras = self.env.step(executed_actions)
            truncated = (
                extras.get(
                    "time_outs",
                    torch.zeros(
                        self.env.num_envs, dtype=torch.bool, device=self.device
                    ),
                )
                .to(device=self.device, dtype=torch.bool)
                .clone()
            )
            terminated = dones.to(self.device).bool() & ~truncated

            fields: dict[str, torch.Tensor] = {
                "state": curr_states,
                "action": executed_actions,
                "prev_action": prev_action,
                "motion_time": motion_times,
                "terminated": terminated,
                "truncated": truncated,
                "sim_ctx": sim_ctx,
            }
            if self.stores_actor_obs:
                fields["actor_obs"] = sim_actor_obs
            self.replay_buffer.insert(
                TensorDict(fields, batch_size=[self.env.num_envs])
            )

            self.advance_history(next_obs["actor"], dones)
            self._pending_actor_inputs.append(actor_td.detach().clone())

        self.flush_normalization()
        return {
            "reward": rewards.to(self.device).clone(),
            "terminated": terminated,
            "truncated": truncated,
        }

    def flush_normalization(self) -> None:
        """Apply queued actor normalizer updates outside ``torch.inference_mode()``."""
        if not self._pending_actor_inputs:
            return
        self.actor.train()
        for td in self._pending_actor_inputs:
            self.actor.update_normalization(td)
        self._pending_actor_inputs.clear()

    def collect(self, num_steps: int) -> dict[str, float]:
        """Collect ``num_steps`` parallel environment steps and return summary statistics."""
        total_reward = 0.0
        episodes_ended = 0
        for _ in range(num_steps):
            info = self.collect_step()
            total_reward += info["reward"].mean().item()
            episodes_ended += int((info["terminated"] | info["truncated"]).sum().item())
        return {
            "transitions": num_steps * self.env.num_envs,
            "episodes_ended": episodes_ended,
            "mean_reward": total_reward / max(num_steps, 1),
        }
