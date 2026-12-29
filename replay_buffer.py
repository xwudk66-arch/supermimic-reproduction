
from dataclasses import dataclass

import torch
from tensordict import TensorDict


@dataclass(frozen=True)
class FieldSpec:
    dim: int = 0
    dtype: torch.dtype = torch.float32

    def shape(self, num_envs: int, buffer_size: int) -> tuple[int, ...]:
        if self.dim == 0:
            output = (num_envs, buffer_size)
        else:
            output = (num_envs, buffer_size, self.dim)
        return output


class ReplayBuffer:
    def __init__(
        self,
        schema: dict[str, FieldSpec],
        buffer_size: int,
        num_envs: int,
        device: str = "cpu",
    ):  
        if "terminated" not in schema:
            raise ValueError("There is no terminated in schema, check again!")
        if "truncated" not in schema:
            raise ValueError("There is no truncated in schema, check again!")
        self.num_envs = num_envs
        self.buffer_size = buffer_size
        self.device = device
        self.num_transitions = 0
        self._step = 0
        new_schema = {}
        for name, fs in schema.items():
            ts = torch.zeros(fs.shape(self.num_envs, self.buffer_size), dtype=fs.dtype, device = self.device)
            new_schema[name] = ts
        self._storage = TensorDict(new_schema, batch_size = (num_envs, buffer_size))

    def insert(self, td: TensorDict) -> None:
        if len(td.batch_size) != 1:
            raise ValueError("The shape of td is not correct")
        if td.batch_size[0] != self.num_envs:
            raise ValueError("The shape of td is not correct")
        if sorted(list(self._storage.keys())) != sorted(list(td.keys())):
            raise ValueError("The keys in td are not align with that in B")
        self._storage[:, self._step] = td.clone()
        self._step = (self._step + 1)%self.buffer_size
        self.num_transitions = min(self.buffer_size, self.num_transitions + 1)
        return None


    def sample(self, sequence_length: int, batch_size: int) -> TensorDict:
        if sequence_length > self.buffer_size:
            raise ValueError("The sequence_length is too large!")
        if self.num_transitions < sequence_length:
            raise RuntimeError("There are no enough transitions!")
        output = TensorDict(batch_size = (batch_size, sequence_length))
        td = self._storage.clone()
        #First find all the possible logical index and its corresponding physical idx
        if self.buffer_size != self.num_transitions:
            q = 0
        else:
            q = self._step
        logical_start_idx = torch.arange(self.num_transitions - sequence_length + 1, device=self.device)
        #Then calculate the weight of each environment
        #We achieve this by first get the terminated tensor
        se_idx = []
        for i in range(sequence_length):
            se_idx.append(logical_start_idx+i)
        se_idx = torch.stack(se_idx, dim=1)
        se_idx = (se_idx + q)%self.buffer_size
        terminated = td[:, se_idx]["terminated"] | td[:, se_idx]["truncated"]
        info = torch.sum(terminated[:, :, :-1], dim=2)#This records which sequence is legal
        weight = (info == 0).any(dim=1).float()
        if weight.sum() == 0:
            raise RuntimeError("There is no valid sequence!")
        #Then we can try to get the idx for env and sequence
        env_idx = torch.multinomial(weight, num_samples=batch_size, replacement=True)
        weight_1 = (info[env_idx] == 0).float()
        temp_idx = torch.multinomial(weight_1, num_samples=1, replacement=True).squeeze(-1)
        seqc_idx = se_idx[temp_idx]
        #Finally get the output
        output = td[env_idx[:, None], seqc_idx]
        return output


        

    def sample_causal(
        self, sequence_length: int, batch_size: int
    ) -> tuple[TensorDict, torch.Tensor]:
        if sequence_length > self.buffer_size:
            raise ValueError("The sequence_length is too large")
        if self.num_transitions == 0:
            raise RuntimeError("There exists no transitiosn")
        if self.buffer_size != self.num_transitions:
            q = 0
        else:
            q = self._step
        #Get the logical idx for time and the env_idx
        env_idx = torch.randint(low=0, high=self.num_envs, size=(batch_size, ), device=self.device)
        current_age = torch.randint(low=0, high=self.num_transitions, size=(batch_size, ), device=self.device)
        #Trace back from the ending point
        offsets = torch.arange(sequence_length, device=self.device) - (sequence_length - 1)
        ages = current_age[:, None] + offsets[None, :]
        #Get the terminated and truncated information
        safe_ages = ages.clamp(min=0)
        mask = self._storage["terminated"] | self._storage["truncated"]
        phy_idx = (safe_ages + q)%self.buffer_size
        ended = mask[env_idx[:, None], phy_idx]
        #Get valid
        valid = (ages >= 0) & ~ended
        valid[:, -1] = True
        #Propagate reachability from right to left
        reachable = torch.zeros_like(valid)
        reachable[:, -1] = True
        for k in range(sequence_length - 2, -1, -1):
            reachable[:, k] = reachable[:, k + 1] & valid[:, k]
        padded = ~reachable
        #Replace padded positions with the earliest reachable frame
        first_age = torch.where(reachable, ages, current_age[:, None]).amin(
            dim=-1, keepdim=True
        )
        final_ages = torch.where(reachable, ages, first_age)
        #Convert to physical slots and gather from storage
        slot = (final_ages + q) % self.buffer_size
        window = self._storage[env_idx[:, None], slot]
        return window, padded
