from pathlib import Path

import torch
from tensordict import TensorDict

from actor import MultiEncoderAE, build_mlp
from imagination import WorldModelEnv, sample_start
from infrastructure.b0 import make_env
from policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
    gae_returns,
)
from replay_buffer import FieldSpec, ReplayBuffer
from supermimic.learners.policy_learner import gae_returns as official_gae_returns
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import make_motion_task
from supermimic.utils.helpers import extract_action_scale_offset
from world_model import Dynamics, GenCoordRepresentation


def test_b71_gae_returns_hand_worked_and_matches_official():
    # Hand-worked 2-step trajectory:
    # t=1: r_2=2.0, d_2=0.0, V_2=10.0, gamma=0.9, lam=0.5 -> R_1 = 2 + 0.9*(0.5*10 + 0.5*10) = 11.0
    # t=0: r_1=1.0, d_1=0.0, V_1=4.0 -> R_0 = 1 + 0.9*(0.5*4 + 0.5*11) = 1 + 0.9*7.5 = 7.75
    values = torch.tensor([[[3.0]], [[4.0]]])
    last_value = torch.tensor([[10.0]])
    rewards = torch.tensor([[[1.0]], [[2.0]]])
    dones = torch.tensor([[[0.0]], [[0.0]]])
    r = gae_returns(values, last_value, rewards, dones, gamma=0.9, lam=0.5)
    torch.testing.assert_close(r, torch.tensor([[[7.75]], [[11.0]]]))

    # Hard terminal transition at t=0 (d_1=1.0) must NOT bootstrap from V_1 or R_1!
    dones_term = torch.tensor([[[1.0]], [[0.0]]])
    r_term = gae_returns(values, last_value, rewards, dones_term, gamma=0.9, lam=0.5)
    torch.testing.assert_close(r_term[0], torch.tensor([[1.0]]))

    # Random soft-done batch matches official supermimic gae_returns identically.
    torch.manual_seed(73)
    v = torch.randn(32, 16, 1)
    lv = torch.randn(16, 1)
    rw = torch.randn(32, 16, 1)
    dn = torch.rand(32, 16, 1)
    torch.testing.assert_close(
        gae_returns(v, lv, rw, dn, 0.99, 0.95),
        official_gae_returns(v, lv, rw, dn, 0.99, 0.95),
        atol=1e-5,
        rtol=1e-5,
    )


def test_b81_actor_critic_update_freezes_wm_and_updates_actor_and_critic():
    torch.manual_seed(42)
    path = Path(__file__).resolve().parents[1] / "data/b0.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    traj = TensorDict(data, batch_size=[2, 64])
    schema = {
        k: FieldSpec(v.shape[-1] if v.ndim == 3 else 0, v.dtype)
        for k, v in data.items()
    }
    buf = ReplayBuffer(schema=schema, buffer_size=64, num_envs=2, device="cpu")
    for t in range(64):
        buf.insert(traj[:, t])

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
        motion_spec = make_motion_task(rep, obs0["goal"].shape[-1])
        wm_env = WorldModelEnv(dyn, rep, env, [motion_spec], history_length=1)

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
        critic_in = rep.rep_state_dim + obs0["goal"].shape[-1] + sim_ctx.output_dim
        critic = build_mlp(critic_in, (64, 32), output_dim=1)

        cfg = ActorCriticPolicyLearnerCfg(
            lr=1e-3,
            num_batches=1,
            batch_size=8,
            horizon=6,
            gamma=0.99,
            lam=0.95,
            critic_epochs=2,
            critic_minibatches=2,
        )
        learner = ActorCriticPolicyLearner(actor, critic, wm_env, cfg, device="cpu")

        wm_before = [p.detach().clone() for p in dyn.parameters()]
        actor_before = [p.detach().clone() for p in actor.parameters()]
        critic_before = [p.detach().clone() for p in critic.parameters()]

        starts = [sample_start(buf, history_length=1, batch_size=8)]
        logs = learner.update(starts)

        assert "Policy/reward" in logs and torch.isfinite(logs["Policy/reward"])
        assert "Policy/grad_norm" in logs and logs["Policy/grad_norm"] > 0
        assert "Policy/value_function" in logs and torch.isfinite(logs["Policy/value_function"])

        # World model weights MUST remain completely unchanged!
        for p0, p1 in zip(wm_before, dyn.parameters(), strict=True):
            torch.testing.assert_close(p0, p1)
        # Actor AND Critic weights MUST both have updated!
        assert any(
            not torch.allclose(p0, p1)
            for p0, p1 in zip(actor_before, actor.parameters(), strict=True)
        )
        assert any(
            not torch.allclose(p0, p1)
            for p0, p1 in zip(critic_before, critic.parameters(), strict=True)
        )
    finally:
        env.close()
