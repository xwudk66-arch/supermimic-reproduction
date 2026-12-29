from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from actor import MultiEncoderAE
from replay_buffer import ReplayBuffer
from supermimic.tasks.task_spec import TaskSpec


# ---------------------------------------------------------------------------
# Lightweight faithful mock of RslRlVecEnvWrapper + SimContext + Representation
# (mirrors in-place mutation and auto-reset semantics without starting MuJoCo)
# ---------------------------------------------------------------------------


class FakeRepresentation:
    def __init__(
        self,
        full_state_dim: int = 15,
        rep_state_dim: int = 12,
        proprio_dim: int = 10,
        actor_obs_mode: str = "rep_state",
        noise_scale: float = 0.05,
    ) -> None:
        self.full_state_dim = full_state_dim
        self.rep_state_dim = rep_state_dim
        self.proprio_dim = proprio_dim
        self.actor_obs_mode = actor_obs_mode
        self.noise_scale = noise_scale

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        return full_state[..., : self.rep_state_dim]

    def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
        return full_state[..., :7]

    def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
        return obs + (torch.rand_like(obs) * 2.0 - 1.0) * self.noise_scale

    def compute_actor_sensor(
        self, rep_state: torch.Tensor, proprio: torch.Tensor, noisy: bool = False
    ) -> torch.Tensor:
        if self.actor_obs_mode == "rep_state":
            # rep_state (12) + last_action slice from proprio (4) -> 16
            return torch.cat([rep_state, proprio[..., -4:]], dim=-1)
        return self.add_proprio_noise(proprio) if noisy else proprio


class FakeSimContext:
    def __init__(self, dim: int = 6) -> None:
        self.output_dim = dim

    def read(self, base_env) -> torch.Tensor:
        return base_env._sim_ctx


class FakeVecEnv:
    """Vectorized env mock that mutates internal tensors IN PLACE inside step()
    and auto-resets finished envs — catching missing .clone() or wrong timing."""

    def __init__(
        self,
        num_envs: int = 2,
        full_state_dim: int = 15,
        proprio_dim: int = 10,
        num_actions: int = 4,
        sim_ctx_dim: int = 6,
        fail_at: dict[int, int] | None = None,
        timeout_at: dict[int, int] | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.device = "cpu"
        self._full_dim = full_state_dim
        self._proprio_dim = proprio_dim
        self._fail_at = fail_at or {}
        self._timeout_at = timeout_at or {}
        self.executed_actions: list[torch.Tensor] = []

        self._motion = SimpleNamespace(
            time_steps=torch.zeros(num_envs, dtype=torch.long),
            motion=SimpleNamespace(tag="fake_motion"),
        )
        self._action_manager = SimpleNamespace(
            action=torch.zeros(num_envs, num_actions)
        )
        self._sim_ctx = torch.arange(num_envs * sim_ctx_dim, dtype=torch.float32).view(
            num_envs, sim_ctx_dim
        )
        self.unwrapped = SimpleNamespace(
            action_manager=self._action_manager,
            command_manager=SimpleNamespace(get_term=lambda name: self._motion),
            _sim_ctx=self._sim_ctx,
        )
        self._step_count = 0
        self._obs = self._make_obs(0.0)

    def _make_obs(self, tag: float) -> TensorDict:
        env_base = (torch.arange(self.num_envs, dtype=torch.float32) * 100.0 + tag)[:, None]
        full = env_base.expand(self.num_envs, self._full_dim).clone()
        actor = torch.cat(
            [
                env_base.expand(self.num_envs, self._proprio_dim - self.num_actions).clone(),
                self._action_manager.action.clone(),
            ],
            dim=-1,
        )
        return TensorDict({"full_state": full, "actor": actor}, batch_size=[self.num_envs])

    def reset(self):
        self._step_count = 0
        self._motion.time_steps.zero_()
        self._action_manager.action.zero_()
        self._obs = self._make_obs(0.0)
        return self._obs, {}

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(self, action: torch.Tensor):
        assert action.shape == (self.num_envs, self.num_actions)
        self.executed_actions.append(action.detach().clone())

        # Mutate action_manager and time_steps IN PLACE (just like real mjlab!)
        self._action_manager.action.copy_(action)
        self._motion.time_steps.add_(1)
        self._step_count += 1

        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        time_outs = torch.zeros(self.num_envs, dtype=torch.bool)
        for e in range(self.num_envs):
            if self._fail_at.get(e) == self._step_count:
                terminated[e] = True
            if self._timeout_at.get(e) == self._step_count:
                time_outs[e] = True
        dones = (terminated | time_outs).long()

        # Auto-reset finished environments in place before building next_obs
        for e in range(self.num_envs):
            if dones[e]:
                self._motion.time_steps[e] = 0
                self._action_manager.action[e].zero_()

        # Mutate previous obs tensors in place to catch uncloned references!
        new_obs = self._make_obs(float(self._step_count))
        self._obs["full_state"].copy_(new_obs["full_state"])
        self._obs["actor"].copy_(new_obs["actor"])

        rewards = torch.full((self.num_envs,), float(self._step_count))
        extras = {"time_outs": time_outs}
        return self._obs, rewards, dones, extras


def make_fake_setup(
    *,
    num_envs: int = 2,
    actor_obs_mode: str = "rep_state",
    history_length: int = 1,
    action_noise_std: float = 0.0,
    buffer_size: int = 32,
    fail_at: dict[int, int] | None = None,
    timeout_at: dict[int, int] | None = None,
):
    from collector import DataCollector, build_buffer_schema

    torch.manual_seed(73)
    rep = FakeRepresentation(actor_obs_mode=actor_obs_mode)
    sim_ctx = FakeSimContext(dim=6)
    env = FakeVecEnv(
        num_envs=num_envs,
        full_state_dim=rep.full_state_dim,
        proprio_dim=rep.proprio_dim,
        num_actions=4,
        sim_ctx_dim=sim_ctx.output_dim,
        fail_at=fail_at,
        timeout_at=timeout_at,
    )

    def extract_motion(motion, motion_times, aux_state):
        return motion_times.float()[:, None].expand(-1, 8) + aux_state[:, :1] * 0.01

    specs = [TaskSpec(name="motion", goal_dim=8, extract_training_goal=extract_motion)]
    obs_dim = (
        rep.rep_state_dim + env.num_actions
        if actor_obs_mode == "rep_state"
        else rep.proprio_dim
    )
    actor = MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=env.num_actions,
        task_specs=specs,
        slot_mix={"motion": 1.0},
        latent_dim=6,
        hidden_dims=(16,),
        latent_bc_weight=0.0,
        history_length=history_length,
    )
    schema = build_buffer_schema(
        full_state_dim=rep.full_state_dim,
        num_actions=env.num_actions,
        sim_ctx_dim=sim_ctx.output_dim,
        actor_obs_mode=actor_obs_mode,
        history_length=history_length,
        proprio_obs_dim=rep.proprio_dim,
    )
    buf = ReplayBuffer(schema=schema, buffer_size=buffer_size, num_envs=num_envs, device="cpu")
    collector = DataCollector(
        env=env,
        actor=actor,
        replay_buffer=buf,
        representation=rep,
        sim_context=sim_ctx,
        task_specs=specs,
        history_length=history_length,
        action_noise_std=action_noise_std,
        device="cpu",
    )
    return collector, env, actor, buf, rep


# ---------------------------------------------------------------------------
# B3.1 — build_buffer_schema
# ---------------------------------------------------------------------------


def test_b31_schema_rep_state_and_proprio():
    from collector import build_buffer_schema

    s1 = build_buffer_schema(
        full_state_dim=71,
        num_actions=29,
        sim_ctx_dim=33,
        actor_obs_mode="rep_state",
        history_length=1,
    )
    assert set(s1.keys()) == {
        "state",
        "action",
        "prev_action",
        "motion_time",
        "terminated",
        "truncated",
        "sim_ctx",
    }
    assert s1["state"].dim == 71 and s1["state"].dtype == torch.float32
    assert s1["action"].dim == 29 and s1["prev_action"].dim == 29
    assert s1["sim_ctx"].dim == 33
    assert s1["motion_time"].dim == 0 and s1["motion_time"].dtype == torch.long
    assert s1["terminated"].dim == 0 and s1["terminated"].dtype == torch.bool
    assert s1["truncated"].dim == 0 and s1["truncated"].dtype == torch.bool

    # Proprio with history_length == 1 does NOT need actor_obs.
    s2 = build_buffer_schema(
        71, 29, 33, actor_obs_mode="proprio", history_length=1, proprio_obs_dim=93
    )
    assert "actor_obs" not in s2

    # Proprio with history_length > 1 MUST include actor_obs.
    s3 = build_buffer_schema(
        71, 29, 33, actor_obs_mode="proprio", history_length=4, proprio_obs_dim=93
    )
    assert "actor_obs" in s3 and s3["actor_obs"].dim == 93

    # Missing proprio_obs_dim when required must raise ValueError.
    with pytest.raises(ValueError):
        build_buffer_schema(71, 29, 33, actor_obs_mode="proprio", history_length=4)


# ---------------------------------------------------------------------------
# B3.2 — DataCollector.__init__ & validation
# ---------------------------------------------------------------------------


def test_b32_init_and_validation():
    from collector import DataCollector

    collector, env, actor, buf, rep = make_fake_setup(
        actor_obs_mode="rep_state", history_length=1
    )
    assert collector.history_length == 1
    assert not collector.stores_actor_obs

    # history_length > 1 with rep_state mode must be rejected (matches official runner).
    with pytest.raises(ValueError):
        DataCollector(
            env=env,
            actor=actor,
            replay_buffer=buf,
            representation=rep,
            sim_context=FakeSimContext(),
            task_specs=actor.task_specs,
            history_length=4,
            action_noise_std=0.1,
            device="cpu",
        )

    # Negative action_noise_std must be rejected.
    with pytest.raises(ValueError):
        DataCollector(
            env=env,
            actor=actor,
            replay_buffer=buf,
            representation=rep,
            sim_context=FakeSimContext(),
            task_specs=actor.task_specs,
            history_length=1,
            action_noise_std=-0.1,
            device="cpu",
        )


# ---------------------------------------------------------------------------
# B3.3 — Observation history ring (seed, collection_history, advance)
# ---------------------------------------------------------------------------


def test_b33_history_ring_single_frame():
    collector, _, _, _, _ = make_fake_setup(actor_obs_mode="rep_state", history_length=1)
    obs0 = collector.reset()
    assert obs0.batch_size == (2,)
    sensor = torch.randn(2, 16)
    h = collector.collection_history(sensor)
    assert h.shape == (2, 1, 16)
    torch.testing.assert_close(h[:, 0], sensor)


def test_b33_history_ring_multi_frame_and_selective_reset():
    collector, _, _, _, _ = make_fake_setup(actor_obs_mode="proprio", history_length=4)
    assert collector.stores_actor_obs
    collector.reset()

    # After reset, all 4 slots of each env must share ONE identical noised frame.
    h0 = collector.collection_history(torch.zeros(2, 10)).clone()
    assert h0.shape == (2, 4, 10)
    assert (h0.diff(dim=1) == 0).all()

    # Step 1: neither env resets -> both shift left and append new frame.
    next_obs1 = torch.full((2, 10), 10.0)
    collector.advance_history(next_obs1, dones=torch.tensor([0, 0]))
    h1 = collector.collection_history(torch.zeros(2, 10)).clone()
    torch.testing.assert_close(h1[:, :3], h0[:, 1:])
    assert (h1[:, 3] - 10.0).abs().max() <= 0.05 + 1e-6

    # Step 2: ONLY env 0 resets -> env 0 repeats its single new frame across all 4 slots,
    # while env 1 shifts normally without losing its previous history!
    next_obs2 = torch.tensor([[50.0] * 10, [20.0] * 10])
    collector.advance_history(next_obs2, dones=torch.tensor([1, 0]))
    h2 = collector.collection_history(torch.zeros(2, 10)).clone()
    assert (h2[0].diff(dim=0) == 0).all()
    assert (h2[0, -1] - 50.0).abs().max() <= 0.05 + 1e-6
    torch.testing.assert_close(h2[1, :3], h1[1, 1:])
    assert (h2[1, 3] - 20.0).abs().max() <= 0.05 + 1e-6


# ---------------------------------------------------------------------------
# B3.4 — build_actor_obs
# ---------------------------------------------------------------------------


def test_b34_build_actor_obs_shapes_and_keys():
    collector, env, _, _, _ = make_fake_setup(actor_obs_mode="rep_state", history_length=1)
    obs = collector.reset()
    mt = env.unwrapped.command_manager.get_term("motion").time_steps.clone()
    td = collector.build_actor_obs(obs["full_state"], obs["actor"], mt)
    assert td.batch_size == (2,)
    assert set(td.keys()) == {"history", "goal_motion"}
    assert td["history"].shape == (2, 1, 16)
    assert td["goal_motion"].shape == (2, 8)


# ---------------------------------------------------------------------------
# B3.5 — collect_step, action noise, timing alignment, termination split, flush_normalization
# ---------------------------------------------------------------------------


def test_b35_timing_snapshots_and_done_split():
    # Env 0 fails at step 2; env 1 both fails AND times out at step 3 (timeout wins!).
    collector, env, actor, buf, _ = make_fake_setup(
        num_envs=2,
        actor_obs_mode="rep_state",
        history_length=1,
        action_noise_std=0.0,
        fail_at={0: 2, 1: 3},
        timeout_at={1: 3},
    )
    collector.reset()
    stats = collector.collect(num_steps=4)

    assert buf.num_transitions == 4
    assert stats["transitions"] == 8
    assert stats["episodes_ended"] == 2

    # Pre-step state snapshots must NOT be overwritten by later in-place env.step() mutations!
    stored_state_t0 = buf._storage["state"][:, 0, 0]
    stored_state_t1 = buf._storage["state"][:, 1, 0]
    torch.testing.assert_close(stored_state_t0, torch.tensor([0.0, 100.0]))
    torch.testing.assert_close(stored_state_t1, torch.tensor([1.0, 101.0]))

    # Pre-step motion_time snapshots (env 0 resets after step 2 -> step index 2 has time 0).
    assert buf._storage["motion_time"][0, :4].tolist() == [0, 1, 0, 1]
    assert buf._storage["motion_time"][1, :4].tolist() == [0, 1, 2, 0]

    # Mutual exclusivity of terminated and truncated:
    # step index 1 is 2nd step (env 0 fails -> terminated=True, truncated=False)
    # step index 2 is 3rd step (env 1 both fails and times out -> truncated=True, terminated=False)
    assert buf._storage["terminated"][0, 1].item() is True
    assert buf._storage["truncated"][0, 1].item() is False
    assert buf._storage["truncated"][1, 2].item() is True
    assert buf._storage["terminated"][1, 2].item() is False
    assert not (buf._storage["terminated"] & buf._storage["truncated"]).any()

    # Normalization must have been flushed outside inference_mode for all 4 * 2 = 8 samples!
    assert actor.obs_normalizer.count.item() == 8
    assert actor.goal_normalizers["motion"].count.item() == 8


def test_b35_exploration_noise_stored_as_executed_action():
    collector, env, _, buf, _ = make_fake_setup(
        num_envs=2,
        actor_obs_mode="rep_state",
        history_length=1,
        action_noise_std=0.2,
    )
    collector.reset()
    collector.collect(num_steps=5)

    # Every stored action in ReplayBuffer MUST equal the exact noisy action executed by env.step()!
    for t in range(5):
        torch.testing.assert_close(buf._storage["action"][:, t], env.executed_actions[t])

    # Because no env reset, prev_action at t+1 must match executed action at t!
    torch.testing.assert_close(
        buf._storage["prev_action"][:, 1:5], buf._storage["action"][:, 0:4]
    )

    # With noise_std=0.2, executed actions must differ from clean deterministic actor output.
    # (Re-running step 0 with noise_std=0 would differ from noisy executed_actions[0].)
    assert buf._storage["action"][:, :5].std().item() > 0.05


# ---------------------------------------------------------------------------
# B3.6 — End-to-End Integration with REAL SuperMimic-GenCoord-G1 MuJoCo Env
# ---------------------------------------------------------------------------


def test_b36_real_g1_mujoco_collection_rep_state():
    from collector import DataCollector, build_buffer_schema
    from infrastructure.b0 import make_env
    from supermimic.envs.world_model_env import sample_start
    from supermimic.representations import create_representation
    from supermimic.sim_context import SimContext
    from supermimic.tasks.task_spec import make_motion_task

    torch.manual_seed(42)
    env = make_env(num_envs=2, device="cpu")
    try:
        base = env.unwrapped
        obs0, _ = env.reset()
        sim_ctx = SimContext.from_env(base)
        default_q = base.scene["robot"].data.default_joint_pos[0]
        rep = create_representation(
            "gencoord",
            obs0["full_state"].shape[-1],
            env.num_actions,
            base.step_dt,
            base.cfg.decimation,
            default_q,
            actor_obs_mode="rep_state",
        )
        rep.bind(base, sim_ctx)

        motion_spec = make_motion_task(rep, obs0["goal"].shape[-1])
        actor = MultiEncoderAE(
            obs_dim=rep.rep_state_dim + env.num_actions,
            action_dim=env.num_actions,
            task_specs=[motion_spec],
            slot_mix={"motion": 1.0},
            latent_dim=32,
            hidden_dims=(64, 32),
            latent_bc_weight=0.0,
            history_length=1,
        )
        schema = build_buffer_schema(
            full_state_dim=rep.full_state_dim,
            num_actions=env.num_actions,
            sim_ctx_dim=sim_ctx.output_dim,
            actor_obs_mode="rep_state",
            history_length=1,
        )
        buf = ReplayBuffer(schema=schema, buffer_size=32, num_envs=2, device="cpu")
        collector = DataCollector(
            env=env,
            actor=actor,
            replay_buffer=buf,
            representation=rep,
            sim_context=sim_ctx,
            task_specs=[motion_spec],
            history_length=1,
            action_noise_std=0.1,
            device="cpu",
        )

        collector.reset()
        summary = collector.collect(num_steps=12)
        assert summary["transitions"] == 24
        assert buf.num_transitions == 12
        assert actor.obs_normalizer.count.item() == 24
        assert actor.goal_normalizers["motion"].count.item() == 24

        # Verify collected transitions form valid continuous sequences for B5 World Model!
        w = buf.sample(sequence_length=4, batch_size=16)
        assert w["state"].shape == (16, 4, 71)
        assert w["action"].shape == (16, 4, 29)
        assert not (w["terminated"] | w["truncated"])[:, :-1].any()
        assert (w["motion_time"].diff(dim=1) == 1).all()
        torch.testing.assert_close(w["prev_action"][:, 1:], w["action"][:, :-1])

        # Verify official sample_start works directly on the collected ReplayBuffer!
        start = sample_start(buf, history_length=1, batch_size=8)
        assert start.batch_size == (8,)
        assert start["state"].shape == (8, 71)
    finally:
        env.close()


def test_b36_real_g1_mujoco_collection_proprio_history():
    from collector import DataCollector, build_buffer_schema
    from infrastructure.b0 import make_env
    from supermimic.envs.world_model_env import sample_start
    from supermimic.representations import create_representation
    from supermimic.sim_context import SimContext
    from supermimic.tasks.task_spec import make_motion_task

    torch.manual_seed(42)
    env = make_env(num_envs=2, device="cpu")
    try:
        base = env.unwrapped
        obs0, _ = env.reset()
        sim_ctx = SimContext.from_env(base)
        default_q = base.scene["robot"].data.default_joint_pos[0]
        rep = create_representation(
            "gencoord",
            obs0["full_state"].shape[-1],
            env.num_actions,
            base.step_dt,
            base.cfg.decimation,
            default_q,
            actor_obs_mode="proprio",
        )
        rep.bind(base, sim_ctx)

        motion_spec = make_motion_task(rep, obs0["goal"].shape[-1])
        actor = MultiEncoderAE(
            obs_dim=rep.proprio_obs_dim(env.num_actions),
            action_dim=env.num_actions,
            task_specs=[motion_spec],
            slot_mix={"motion": 1.0},
            latent_dim=32,
            hidden_dims=(64, 32),
            latent_bc_weight=0.0,
            history_length=4,
        )
        schema = build_buffer_schema(
            full_state_dim=rep.full_state_dim,
            num_actions=env.num_actions,
            sim_ctx_dim=sim_ctx.output_dim,
            actor_obs_mode="proprio",
            history_length=4,
            proprio_obs_dim=rep.proprio_obs_dim(env.num_actions),
        )
        buf = ReplayBuffer(schema=schema, buffer_size=16, num_envs=2, device="cpu")
        collector = DataCollector(
            env=env,
            actor=actor,
            replay_buffer=buf,
            representation=rep,
            sim_context=sim_ctx,
            task_specs=[motion_spec],
            history_length=4,
            action_noise_std=0.1,
            device="cpu",
        )

        collector.reset()
        collector.collect(num_steps=8)
        assert buf.num_transitions == 8
        assert "actor_obs" in buf._storage.keys()

        # Official sample_start with history_length=4 must produce sensor_window + pad_mask!
        start = sample_start(buf, history_length=4, batch_size=8)
        assert start["sensor_window"].shape == (8, 4, 93)
        assert start["pad_mask"].shape == (8, 4)
        torch.testing.assert_close(start["sensor_window"][:, -1], start["actor_obs"])
    finally:
        env.close()
