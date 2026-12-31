from pathlib import Path

import torch
from tensordict import TensorDict

from actor import MultiEncoderAE
from imagination import WorldModelEnv, sample_start
from infrastructure.b0 import make_env
from replay_buffer import FieldSpec, ReplayBuffer
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import make_motion_task
from supermimic.utils.helpers import extract_action_scale_offset
from world_model import Dynamics, GenCoordRepresentation


def _load_b0_buffer():
    path = Path(__file__).resolve().parents[1] / "data/b0.pt"
    assert path.exists(), "Run infrastructure/b0.py first"
    data = torch.load(path, map_location="cpu", weights_only=True)
    traj = TensorDict(data, batch_size=[2, 64])
    schema = {
        k: FieldSpec(v.shape[-1] if v.ndim == 3 else 0, v.dtype)
        for k, v in data.items()
    }
    buf = ReplayBuffer(schema=schema, buffer_size=64, num_envs=2, device="cpu")
    for t in range(64):
        buf.insert(traj[:, t])
    return buf


def test_b61_world_model_env_rollout_and_differentiability():
    torch.manual_seed(73)
    buf = _load_b0_buffer()
    env = make_env(num_envs=2, device="cpu")
    try:
        base = env.unwrapped
        obs0, _ = env.reset()
        sim_ctx = SimContext.from_env(base)
        default_q = base.scene["robot"].data.default_joint_pos[0]
        rep = GenCoordRepresentation(
            env.num_actions,
            default_q,
            dt=base.step_dt,
            decimation=base.cfg.decimation,
            actor_obs_mode="rep_state",
        )
        rep.bind(base, sim_ctx)
        scale, offset = extract_action_scale_offset(env)
        dyn = Dynamics(rep, env.num_actions, sim_ctx.output_dim, scale, offset, (64, 64))
        dyn.eval()
        dyn.requires_grad_(False)

        motion_spec = make_motion_task(rep, obs0["goal"].shape[-1])
        wm_env = WorldModelEnv(
            dynamics=dyn,
            representation=rep,
            env=env,
            task_specs=[motion_spec],
            history_length=1,
            termination_softness=0.05,
        )

        # Verify max_step_reward matches dt * sum(positive weights) = 0.02 * (0.5+0.5+1+1+1+1) = 0.10
        assert abs(wm_env.max_step_reward - 0.10) < 1e-6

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

        start = sample_start(buf, history_length=1, batch_size=8)
        obs = wm_env.reset(start)
        assert obs["history"].shape == (8, 1, 97)
        assert obs["goal_motion"].shape == (8, 670)
        assert obs["critic"].shape == (8, 68 + 670 + 33)

        # Roll out 6 differentiable imagined steps; verify later reward depends on earlier action!
        actions_seq = []
        rewards_seq = []
        term_probs_seq = []
        for _ in range(6):
            a = actor(obs)
            a.retain_grad()
            actions_seq.append(a)
            obs, r, p = wm_env.step(a)
            rewards_seq.append(r)
            term_probs_seq.append(p)

        for r, p in zip(rewards_seq, term_probs_seq, strict=True):
            assert r.shape == (8,) and torch.isfinite(r).all()
            assert p.shape == (8,) and ((p >= 0.0) & (p <= 1.0)).all()

        # Differentiate ONLY the final step's reward w.r.t. the VERY FIRST action a_0!
        rewards_seq[-1].mean().backward()
        assert actions_seq[0].grad is not None and actions_seq[0].grad.abs().sum() > 0
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())
        assert all(p.grad is None for p in dyn.parameters())
    finally:
        env.close()


def test_b62_world_model_env_proprio_history_warmstart():
    torch.manual_seed(73)
    buf = _load_b0_buffer()
    env = make_env(num_envs=2, device="cpu")
    try:
        base = env.unwrapped
        obs0, _ = env.reset()
        sim_ctx = SimContext.from_env(base)
        default_q = base.scene["robot"].data.default_joint_pos[0]
        rep = GenCoordRepresentation(
            env.num_actions,
            default_q,
            dt=base.step_dt,
            decimation=base.cfg.decimation,
            actor_obs_mode="proprio",
        )
        rep.bind(base, sim_ctx)
        scale, offset = extract_action_scale_offset(env)
        dyn = Dynamics(rep, env.num_actions, sim_ctx.output_dim, scale, offset, (32, 32))
        motion_spec = make_motion_task(rep, obs0["goal"].shape[-1])
        wm_env = WorldModelEnv(
            dynamics=dyn,
            representation=rep,
            env=env,
            task_specs=[motion_spec],
            history_length=4,
            termination_softness=0.05,
        )

        start = sample_start(buf, history_length=4, batch_size=8)
        obs = wm_env.reset(start)
        assert obs["history"].shape == (8, 4, 93)
        next_obs, r, p = wm_env.step(torch.zeros(8, 29))
        assert next_obs["history"].shape == (8, 4, 93)
        assert r.shape == (8,) and p.shape == (8,)
    finally:
        env.close()
