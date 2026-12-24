"""B1 learner workspace. See assignments/B1.md."""

from dataclasses import dataclass

import torch
from tensordict import TensorDict


@dataclass(frozen=True)
class FieldSpec:
    dim: int = 0
    dtype: torch.dtype = torch.float32

    def shape(self, num_envs: int, buffer_size: int) -> tuple[int, ...]:
        raise NotImplementedError("B1.1")


class ReplayBuffer:
    def __init__(
        self,
        schema: dict[str, FieldSpec],
        buffer_size: int,
        num_envs: int,
        device: str = "cpu",
    ):
        raise NotImplementedError("B1.2")

    def insert(self, td: TensorDict) -> None:
        raise NotImplementedError("B1.3")

    def sample(self, sequence_length: int, batch_size: int) -> TensorDict:
        raise NotImplementedError("B1.4")

    def sample_causal(
        self, sequence_length: int, batch_size: int
    ) -> tuple[TensorDict, torch.Tensor]:
        raise NotImplementedError("B1.5")
