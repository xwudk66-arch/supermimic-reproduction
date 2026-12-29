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
    raise NotImplementedError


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
        raise NotImplementedError

    @property
    def stores_actor_obs(self) -> bool:
        """Whether ``actor_obs`` should be written into the replay buffer."""
        raise NotImplementedError

    def seed_history(self, actor_obs: torch.Tensor) -> None:
        """Initialize the real-sim observation history ring after ``env.reset()``."""
        raise NotImplementedError

    def collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
        """Return ``(E, H, obs_dim)`` history window for the current actor step."""
        raise NotImplementedError

    def advance_history(
        self, next_actor_obs: torch.Tensor, dones: torch.Tensor
    ) -> None:
        """Shift the history ring by one step; reset rows repeat their single noised frame."""
        raise NotImplementedError

    def reset(self) -> TensorDict:
        """Reset the vectorized env, clear pending queues, and seed the history ring."""
        raise NotImplementedError

    def build_actor_obs(
        self,
        curr_states: torch.Tensor,
        sim_actor_obs: torch.Tensor,
        motion_times: torch.Tensor,
    ) -> TensorDict:
        """Build the Actor input TensorDict (``history`` + ``goal_<name>``) for the current step."""
        raise NotImplementedError

    def collect_step(self) -> dict[str, torch.Tensor]:
        """Run one parallel env step, insert transition into replay buffer, advance history, and flush norms."""
        raise NotImplementedError

    def flush_normalization(self) -> None:
        """Apply queued actor normalizer updates outside ``torch.inference_mode()``."""
        raise NotImplementedError

    def collect(self, num_steps: int) -> dict[str, float]:
        """Collect ``num_steps`` parallel environment steps and return summary statistics."""
        raise NotImplementedError
