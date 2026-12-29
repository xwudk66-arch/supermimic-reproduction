from pathlib import Path

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td


@pytest.fixture
def api(request):
    if request.config.getoption("--reference"):
        import supermimic.models as module
    else:
        import actor as module
    torch.manual_seed(73)
    return module


def make_specs(motion_dim: int = 16, vel_dim: int = 3) -> list[TaskSpec]:
    dummy = lambda *args: torch.zeros(1)
    return [
        TaskSpec(name="motion", goal_dim=motion_dim, extract_training_goal=dummy),
        TaskSpec(name="velocity", goal_dim=vel_dim, extract_training_goal=dummy),
    ]


def make_actor(
    api,
    *,
    obs_dim: int = 12,
    action_dim: int = 6,
    task_specs: list[TaskSpec] | None = None,
    slot_mix: dict[str, float] | None = None,
    latent_dim: int = 8,
    hidden_dims: tuple[int, ...] = (16, 8),
    latent_bc_weight: float = 0.1,
    history_length: int = 1,
):
    specs = make_specs() if task_specs is None else task_specs
    mix = {"motion": 1.0, "velocity": 0.0} if slot_mix is None else slot_mix
    return api.MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=action_dim,
        task_specs=specs,
        slot_mix=mix,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        latent_bc_weight=latent_bc_weight,
        history_length=history_length,
    )


def make_obs_td(
    batch_size: int = 8,
    history_length: int = 1,
    obs_dim: int = 12,
    motion_dim: int = 16,
    vel_dim: int = 3,
    *,
    requires_grad: bool = False,
) -> TensorDict:
    history = torch.randn(batch_size, history_length, obs_dim, requires_grad=requires_grad)
    goals = {
        "motion": torch.randn(batch_size, motion_dim, requires_grad=requires_grad),
        "velocity": torch.randn(batch_size, vel_dim, requires_grad=requires_grad),
    }
    return build_actor_obs_td(goals, history)


# ---------------------------------------------------------------------------
# B2.1 — build_mlp
# ---------------------------------------------------------------------------


def test_b21_mlp_layers_and_shape(api):
    net = api.build_mlp(input_dim=10, hidden_dims=(32, 16), output_dim=4)
    assert isinstance(net, nn.Sequential)
    types = [type(m) for m in net]
    assert types == [
        nn.Linear,
        nn.LayerNorm,
        nn.GELU,
        nn.Linear,
        nn.LayerNorm,
        nn.GELU,
        nn.Linear,
    ]
    assert net[0].in_features == 10 and net[0].out_features == 32
    assert net[3].in_features == 32 and net[3].out_features == 16
    assert net[6].in_features == 16 and net[6].out_features == 4
    y = net(torch.randn(5, 10))
    assert y.shape == (5, 4)


def test_b21_mlp_empty_hidden(api):
    net = api.build_mlp(input_dim=7, hidden_dims=(), output_dim=3)
    assert len(net) == 1 and isinstance(net[0], nn.Linear)
    y = net(torch.randn(2, 7))
    assert y.shape == (2, 3)


# ---------------------------------------------------------------------------
# B2.2 — MultiEncoderAE.__init__
# ---------------------------------------------------------------------------


def test_b22_init_structure(api):
    actor = make_actor(api, obs_dim=12, action_dim=6, latent_dim=8, history_length=4)
    assert isinstance(actor, nn.Module)
    assert actor.obs_dim == 12
    assert actor.history_length == 4
    assert actor.latent_dim == 8
    assert actor.latent_bc_weight == 0.1
    assert set(actor.encoders.keys()) == {"motion", "velocity"}
    assert set(actor.goal_normalizers.keys()) == {"motion", "velocity"}
    # Decoder input width = latent_dim + history_length * obs_dim = 8 + 4 * 12 = 56
    assert actor.decoder[0].in_features == 56
    assert actor.decoder[-1].out_features == 6
    assert actor.encoders["motion"][0].in_features == 16
    assert actor.encoders["motion"][-1].out_features == 8
    assert actor.encoders["velocity"][0].in_features == 3
    assert actor.encoders["velocity"][-1].out_features == 8


def test_b22_empty_task_specs_raises(api):
    with pytest.raises(ValueError):
        api.MultiEncoderAE(
            obs_dim=12,
            action_dim=6,
            task_specs=[],
            slot_mix={},
            latent_dim=8,
            hidden_dims=(16,),
            latent_bc_weight=0.0,
            history_length=1,
        )


# ---------------------------------------------------------------------------
# B2.3 — set_slot_mix & slot_ranges
# ---------------------------------------------------------------------------


def test_b23_slot_ranges_basic_and_remainder(api):
    actor = make_actor(api, slot_mix={"motion": 0.5, "velocity": 0.5})
    assert actor.slot_ranges(10) == [(0, 5), (5, 10)]
    assert actor.slot_ranges(1) == [(0, 0), (0, 1)]
    actor.set_slot_mix({"motion": 1.0})  # missing task defaults to 0.0
    assert actor.slot_ranges(7) == [(0, 7), (7, 7)]

    specs3 = make_specs() + [
        TaskSpec(name="pose", goal_dim=5, extract_training_goal=lambda *a: torch.zeros(1))
    ]
    actor3 = make_actor(
        api,
        task_specs=specs3,
        slot_mix={"motion": 0.3, "velocity": 0.3, "pose": 0.4},
    )
    ranges = actor3.slot_ranges(10)
    assert ranges == [(0, 3), (3, 6), (6, 10)]
    ranges_odd = actor3.slot_ranges(7)
    assert ranges_odd[0][0] == 0 and ranges_odd[-1][1] == 7
    for (_, hi), (lo, _) in zip(ranges_odd[:-1], ranges_odd[1:], strict=True):
        assert hi == lo


def test_b23_set_slot_mix_validation(api):
    actor = make_actor(api)
    with pytest.raises(ValueError):
        actor.set_slot_mix({"unknown": 1.0})
    with pytest.raises(ValueError):
        actor.set_slot_mix({"motion": 1.2, "velocity": -0.2})
    with pytest.raises(ValueError):
        actor.set_slot_mix({"motion": 0.5, "velocity": 0.3})


# ---------------------------------------------------------------------------
# B2.4 — forward
# ---------------------------------------------------------------------------


def test_b24_forward_single_task_and_history(api):
    actor = make_actor(
        api, obs_dim=12, action_dim=6, history_length=4, slot_mix={"motion": 1.0}
    )
    obs = make_obs_td(batch_size=10, history_length=4, obs_dim=12)
    act = actor(obs)
    assert act.shape == (10, 6)
    assert act.dtype == torch.float32
    assert torch.isfinite(act).all()

    # Modifying velocity goal must not change output when velocity slot is empty.
    obs2 = obs.clone()
    obs2["goal_velocity"] = torch.randn_like(obs2["goal_velocity"]) * 100.0
    torch.testing.assert_close(actor(obs2), act)


def test_b24_forward_multi_task_routing_and_tanh_bound(api):
    actor = make_actor(
        api,
        obs_dim=12,
        action_dim=6,
        latent_dim=8,
        history_length=2,
        slot_mix={"motion": 0.5, "velocity": 0.5},
    )
    obs = make_obs_td(batch_size=8, history_length=2, obs_dim=12)

    # Capture decoder input to verify tanh bounding on z and flattening of history.
    captured = {}

    def hook(_module, inputs, _output):
        captured["dec_in"] = inputs[0].detach()

    handle = actor.decoder.register_forward_hook(hook)
    try:
        act = actor(obs)
    finally:
        handle.remove()

    assert act.shape == (8, 6)
    z = captured["dec_in"][:, :8]
    assert (z.abs() <= 1.0).all()

    # Changing velocity goal affects rows [4:8] only; rows [0:4] stay identical.
    obs_vel_changed = obs.clone()
    obs_vel_changed["goal_velocity"] = obs["goal_velocity"] + 5.0
    act2 = actor(obs_vel_changed)
    torch.testing.assert_close(act2[:4], act[:4])
    assert not torch.allclose(act2[4:], act[4:])

    # Changing motion goal affects rows [0:4] only; rows [4:8] stay identical.
    obs_mot_changed = obs.clone()
    obs_mot_changed["goal_motion"] = obs["goal_motion"] + 5.0
    act3 = actor(obs_mot_changed)
    torch.testing.assert_close(act3[4:], act[4:])
    assert not torch.allclose(act3[:4], act[:4])


def test_b24_forward_gradients_flow_to_inputs_and_weights(api):
    actor = make_actor(api, history_length=3, slot_mix={"motion": 1.0})
    obs = make_obs_td(batch_size=4, history_length=3, requires_grad=True)
    act = actor(obs)
    act.sum().backward()
    assert obs["history"].grad is not None and obs["history"].grad.abs().sum() > 0
    assert obs["goal_motion"].grad is not None and obs["goal_motion"].grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.decoder.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in actor.encoders["motion"].parameters()
    )


# ---------------------------------------------------------------------------
# B2.5 — auxiliary_loss, auxiliary_stats, update_normalization
# ---------------------------------------------------------------------------


def test_b25_aux_loss_values_and_modes(api):
    actor = make_actor(
        api, slot_mix={"motion": 0.5, "velocity": 0.5}, latent_bc_weight=0.25
    )
    assert actor.auxiliary_stats() == {}

    obs = make_obs_td(batch_size=8)
    actor.train()
    actor(obs)
    aux = actor.auxiliary_loss()
    assert aux.shape == (8,)
    assert (aux[:4] == 0.0).all()
    assert (aux[4:] > 0.0).all()

    stats = actor.auxiliary_stats()
    assert "bc_loss" in stats
    torch.testing.assert_close(stats["bc_loss"], aux.mean().detach())
    assert not stats["bc_loss"].requires_grad

    # In eval mode, aux loss must be identically zero.
    actor.eval()
    actor(obs)
    assert (actor.auxiliary_loss() == 0.0).all()

    # With latent_bc_weight == 0.0, aux loss must be identically zero even in train mode.
    actor_zero = make_actor(
        api, slot_mix={"motion": 0.5, "velocity": 0.5}, latent_bc_weight=0.0
    )
    actor_zero.train()
    actor_zero(obs)
    assert (actor_zero.auxiliary_loss() == 0.0).all()


def test_b25_aux_loss_gradient_isolation(api):
    actor = make_actor(
        api, slot_mix={"motion": 0.5, "velocity": 0.5}, latent_bc_weight=0.5
    )
    actor.train()
    obs = make_obs_td(batch_size=8, requires_grad=True)
    actor(obs)
    loss = actor.auxiliary_loss().mean()
    loss.backward()

    # Non-anchor encoder ("velocity") MUST receive gradients.
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in actor.encoders["velocity"].parameters()
    )
    # Anchor encoder ("motion") must NOT receive gradients from aux loss.
    assert all(
        p.grad is None or p.grad.abs().sum() == 0
        for p in actor.encoders["motion"].parameters()
    )
    # Shared decoder must NOT receive gradients from aux loss.
    assert all(
        p.grad is None or p.grad.abs().sum() == 0
        for p in actor.decoder.parameters()
    )
    # Input goals must NOT receive gradients from aux loss (detached before BC).
    assert obs["goal_velocity"].grad is None or obs["goal_velocity"].grad.abs().sum() == 0
    assert obs["goal_motion"].grad is None or obs["goal_motion"].grad.abs().sum() == 0


def test_b25_update_normalization(api):
    actor = make_actor(
        api, obs_dim=4, history_length=3, slot_mix={"motion": 0.5, "velocity": 0.5}
    )
    actor.train()
    # Construct history where older frames have huge values (+1000) and newest frame is ~2.0.
    history = torch.full((8, 3, 4), 1000.0)
    history[:, -1, :] = 2.0
    goal_motion = torch.full((8, 16), 99.0)
    goal_motion[:4] = 5.0
    goal_vel = torch.full((8, 3), -99.0)
    goal_vel[4:] = -3.0
    obs = build_actor_obs_td({"motion": goal_motion, "velocity": goal_vel}, history)

    actor.update_normalization(obs)

    # obs_normalizer must see ONLY the newest frame history[:, -1] (value 2.0), not 1000.0.
    torch.testing.assert_close(actor.obs_normalizer.mean, torch.full((4,), 2.0))
    # Each goal_normalizer must see ONLY its own slot slice.
    torch.testing.assert_close(
        actor.goal_normalizers["motion"].mean, torch.full((16,), 5.0)
    )
    torch.testing.assert_close(
        actor.goal_normalizers["velocity"].mean, torch.full((3,), -3.0)
    )

    # Empty slot normalizer must not update.
    actor_single = make_actor(api, obs_dim=4, slot_mix={"motion": 1.0, "velocity": 0.0})
    actor_single.train()
    actor_single.update_normalization(obs)
    assert actor_single.goal_normalizers["motion"].count.item() == 8
    assert actor_single.goal_normalizers["velocity"].count.item() == 0

    # Eval mode must not update running statistics.
    actor.eval()
    prev_mean = actor.obs_normalizer.mean.clone()
    obs_shift = build_actor_obs_td(
        {"motion": torch.full((8, 16), 500.0), "velocity": torch.full((8, 3), 500.0)},
        torch.full((8, 3, 4), 500.0),
    )
    actor.update_normalization(obs_shift)
    torch.testing.assert_close(actor.obs_normalizer.mean, prev_mean)


# ---------------------------------------------------------------------------
# B2.6 — Integration with B1 ReplayBuffer & real b0.pt dimensions
# ---------------------------------------------------------------------------


def test_b26_integration_with_replay_buffer_and_b0_data(api):
    from replay_buffer import FieldSpec, ReplayBuffer
    from supermimic.envs.world_model_env import sample_start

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

    # Proprio history=4 pipeline: ReplayBuffer -> sample_start -> build_actor_obs_td -> Actor
    start = sample_start(buf, history_length=4, batch_size=16)
    motion_goal_dim = 670
    specs = make_specs(motion_dim=motion_goal_dim, vel_dim=3)
    actor = api.MultiEncoderAE(
        obs_dim=93,
        action_dim=29,
        task_specs=specs,
        slot_mix={"motion": 1.0, "velocity": 0.0},
        latent_dim=32,
        hidden_dims=(64, 32),
        latent_bc_weight=0.1,
        history_length=4,
    )
    goals = {
        "motion": torch.randn(16, motion_goal_dim),
        "velocity": torch.randn(16, 3),
    }
    obs_td = build_actor_obs_td(goals, start["sensor_window"])
    actor.train()
    actor.update_normalization(obs_td)
    actions = actor(obs_td)
    assert actions.shape == (16, 29)
    assert torch.isfinite(actions).all()
    assert actor.obs_normalizer.count.item() == 16


def test_b26_integration_rep_state_and_policy_loss_step(api):
    from supermimic.utils.gencoord_helpers import compute_gencoord_state

    path = Path(__file__).resolve().parents[1] / "data/b0.pt"
    assert path.exists(), "Run infrastructure/b0.py first"
    data = torch.load(path, map_location="cpu", weights_only=True)

    # Real GenCoord rep_state (68) + prev_action (29) = 97 dim, history_length = 1
    rep_state = compute_gencoord_state(data["state"][:, :8])  # (2, 8, 68)
    prev_action = data["prev_action"][:, :8]  # (2, 8, 29)
    sensor = torch.cat([rep_state, prev_action], dim=-1).reshape(16, 1, 97)

    specs = make_specs(motion_dim=670, vel_dim=3)
    actor = api.MultiEncoderAE(
        obs_dim=97,
        action_dim=29,
        task_specs=specs,
        slot_mix={"motion": 0.75, "velocity": 0.25},
        latent_dim=32,
        hidden_dims=(64, 32),
        latent_bc_weight=0.1,
        history_length=1,
    )
    obs_td = build_actor_obs_td(
        {"motion": torch.randn(16, 670), "velocity": torch.randn(16, 3)},
        sensor,
    )
    actor.train()
    actor.update_normalization(obs_td)
    actions = actor(obs_td)
    assert actions.shape == (16, 29)

    # Simulate B8 policy update step: (-surrogate_return + auxiliary_loss).mean()
    loss = (-actions.pow(2).sum(dim=-1) + actor.auxiliary_loss()).mean()
    loss.backward()
    assert any(p.grad is not None for p in actor.decoder.parameters())
    assert any(p.grad is not None for p in actor.encoders["motion"].parameters())
    assert any(p.grad is not None for p in actor.encoders["velocity"].parameters())
