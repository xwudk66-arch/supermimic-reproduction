import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from tensordict import TensorDict

from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td


@pytest.fixture
def api(request):
    if request.config.getoption("--reference"):
        from supermimic.models import Dynamics
        from supermimic.representations import GenCoordRepresentation

        ns = SimpleNamespace(
            GenCoordRepresentation=GenCoordRepresentation,
            Dynamics=Dynamics,
        )
    else:
        import world_model as ns
    torch.manual_seed(73)
    return ns


def make_rep(api, num_joints: int = 4, dt: float = 0.02, decimation: int = 4):
    default_q = torch.linspace(-0.2, 0.2, num_joints)
    rep = api.GenCoordRepresentation(num_joints, default_q)
    rep.dt = dt
    rep.substep_coeff = (decimation + 1) / (2 * decimation)
    return rep, default_q


def make_full_state(
    batch_shape: tuple[int, ...] = (5,),
    num_joints: int = 4,
    *,
    root_pos: torch.Tensor | None = None,
    root_quat: torch.Tensor | None = None,
) -> torch.Tensor:
    if root_pos is None:
        root_pos = torch.randn(*batch_shape, 3)
        root_pos[..., 2] = 0.8
    if root_quat is None:
        q = torch.randn(*batch_shape, 4)
        root_quat = q / q.norm(dim=-1, keepdim=True)
    qj = torch.randn(*batch_shape, num_joints) * 0.3
    lin_vel = torch.randn(*batch_shape, 3) * 0.5
    ang_vel = torch.randn(*batch_shape, 3) * 0.5
    vj = torch.randn(*batch_shape, num_joints) * 1.0
    return torch.cat([root_pos, root_quat, qj, lin_vel, ang_vel, vj], dim=-1)


def yaw_quat(angle: float, batch: int) -> torch.Tensor:
    q = torch.zeros(batch, 4)
    q[:, 0] = math.cos(angle / 2.0)
    q[:, 3] = math.sin(angle / 2.0)
    return q


def make_dynamics(
    api,
    *,
    num_joints: int = 4,
    sim_ctx_dim: int = 6,
    hidden_dims: tuple[int, ...] = (32, 32),
    dt: float = 0.02,
    decimation: int = 4,
):
    rep, default_q = make_rep(api, num_joints=num_joints, dt=dt, decimation=decimation)
    scale = torch.linspace(0.2, 0.5, num_joints).unsqueeze(0)
    offset = default_q.unsqueeze(0)
    dyn = api.Dynamics(
        representation=rep,
        num_actions=num_joints,
        sim_ctx_dim=sim_ctx_dim,
        action_scale=scale,
        action_offset=offset,
        hidden_dims=hidden_dims,
    )
    return rep, dyn, scale, offset


# ---------------------------------------------------------------------------
# B4.1 — GenCoordRepresentation.represent & extract_aux_state
# ---------------------------------------------------------------------------


def test_b41_dims_and_extract_aux(api):
    rep, _ = make_rep(api, num_joints=29)
    assert rep.num_joints == 29
    assert rep.full_state_dim == 71
    assert rep.rep_state_dim == 68
    assert rep.prediction_dim == 35

    full_2d = make_full_state((6,), num_joints=29)
    aux_2d = rep.extract_aux_state(full_2d)
    assert aux_2d.shape == (6, 7)
    torch.testing.assert_close(aux_2d, full_2d[:, :7])

    full_3d = make_full_state((3, 5), num_joints=29)
    aux_3d = rep.extract_aux_state(full_3d)
    assert aux_3d.shape == (3, 5, 7)
    assert rep.represent(full_3d).shape == (3, 5, 68)


def test_b41_represent_upright_and_90deg_yaw(api):
    rep, _ = make_rep(api, num_joints=3)

    # 1) Upright identity orientation: body frame == world frame.
    pos = torch.tensor([[1.5, -2.0, 0.78]])
    quat_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    qj = torch.tensor([[0.1, -0.2, 0.3]])
    v_w = torch.tensor([[1.0, 0.0, 0.0]])
    w_w = torch.tensor([[0.0, 0.0, 0.5]])
    vj = torch.tensor([[-0.5, 0.25, 1.0]])
    full = torch.cat([pos, quat_id, qj, v_w, w_w, vj], dim=-1)

    r = rep.represent(full)
    assert r.shape == (1, 16)
    torch.testing.assert_close(r[:, 0:1], torch.tensor([[0.78]]))
    torch.testing.assert_close(r[:, 1:4], torch.tensor([[0.0, 0.0, -1.0]]))
    torch.testing.assert_close(r[:, 4:7], v_w)
    torch.testing.assert_close(r[:, 7:10], w_w)
    torch.testing.assert_close(r[:, 10:13], qj)
    torch.testing.assert_close(r[:, 13:16], vj)

    # 2) Rotated +90 deg about +Z: world +X velocity becomes body -Y velocity.
    q90 = yaw_quat(math.pi / 2.0, 1)
    full90 = torch.cat([pos, q90, qj, v_w, w_w, vj], dim=-1)
    r90 = rep.represent(full90)
    torch.testing.assert_close(r90[:, 1:4], torch.tensor([[0.0, 0.0, -1.0]]), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(r90[:, 4:7], torch.tensor([[0.0, -1.0, 0.0]]), atol=1e-6, rtol=1e-6)


def test_b41_represent_xy_and_yaw_invariance(api):
    rep, _ = make_rep(api, num_joints=5)
    full = make_full_state((8,), num_joints=5)

    # Shift (x, y) arbitrarily and rotate orientation + world velocities by yaw=1.23 rad.
    q_yaw = yaw_quat(1.23, 8)
    shifted = full.clone()
    shifted[:, 0:2] += torch.tensor([12.3, -45.6])
    shifted[:, 3:7] = quat_mul(q_yaw, full[:, 3:7])
    shifted[:, 12:15] = quat_apply(q_yaw, full[:, 12:15])
    shifted[:, 15:18] = quat_apply(q_yaw, full[:, 15:18])

    torch.testing.assert_close(rep.represent(shifted), rep.represent(full), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# B4.2 — GenCoordRepresentation.apply_prediction
# ---------------------------------------------------------------------------


def test_b42_zero_prediction_constant_velocity(api):
    rep, _ = make_rep(api, num_joints=4, dt=0.02, decimation=4)
    pos = torch.tensor([[0.0, 0.0, 0.8]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    qj = torch.tensor([[0.1, 0.2, -0.1, 0.0]])
    v_w = torch.tensor([[1.0, -0.5, 0.0]])
    w_w = torch.tensor([[0.0, 0.0, 0.0]])
    vj = torch.tensor([[0.5, -1.0, 2.0, 0.0]])
    full = torch.cat([pos, quat, qj, v_w, w_w, vj], dim=-1)

    aux = rep.extract_aux_state(full)
    curr_rep = rep.represent(full)
    pred = torch.zeros(1, rep.prediction_dim)

    next_aux, next_rep = rep.apply_prediction(aux, curr_rep, pred, dt=0.02)
    assert next_aux.shape == (1, 7)
    assert next_rep.shape == (1, 18)
    torch.testing.assert_close(next_aux[:, :3], pos + v_w * 0.02)
    torch.testing.assert_close(next_aux[:, 3:7].norm(dim=-1), torch.ones(1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(next_rep[:, 0:1], next_aux[:, 2:3])
    torch.testing.assert_close(next_rep[:, 10:14], qj + vj * 0.02)
    torch.testing.assert_close(next_rep[:, 14:18], vj)


def test_b42_substep_coeff_and_body_frame_reprojection(api):
    rep, _ = make_rep(api, num_joints=3, dt=0.02, decimation=4)
    assert math.isclose(rep.substep_coeff, 0.625)

    aux = torch.tensor([[0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]])
    curr_rep = torch.tensor([[
        0.8,                  # z
        0.0, 0.0, -1.0,       # g_b
        1.0, 0.0, 0.0,        # v_b
        0.0, 0.0, 0.5,        # w_b
        0.1, 0.2, 0.3,        # qj
        0.4, -0.4, 0.2,       # vj
    ]])
    dv_b = torch.tensor([[0.2, 0.0, -0.1]])
    dw_b = torch.tensor([[0.0, 0.0, 0.4]])
    dvj = torch.tensor([[0.8, -0.8, 0.0]])
    pred = torch.cat([dv_b, dw_b, dvj], dim=-1)

    next_aux, next_rep = rep.apply_prediction(aux, curr_rep, pred, dt=0.02)

    # Joint integration must use c = 0.625 on delta for position, full delta for velocity.
    expected_qj = curr_rep[:, 10:13] + (curr_rep[:, 13:16] + 0.625 * dvj) * 0.02
    expected_vj = curr_rep[:, 13:16] + dvj
    torch.testing.assert_close(next_rep[:, 10:13], expected_qj, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(next_rep[:, 13:16], expected_vj, atol=1e-6, rtol=1e-6)

    # Root pos uses v_pose = v_b + 0.625 * dv_b (since initial quat is identity).
    expected_pos = aux[:, :3] + (curr_rep[:, 4:7] + 0.625 * dv_b) * 0.02
    torch.testing.assert_close(next_aux[:, :3], expected_pos, atol=1e-6, rtol=1e-6)

    # Quaternion stays unit norm; root height z and gravity g_b match next_aux.
    torch.testing.assert_close(next_aux[:, 3:7].norm(dim=-1), torch.ones(1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(next_rep[:, 0:1], next_aux[:, 2:3], atol=1e-6, rtol=1e-6)

    # Because root yaw rotated by w_pose * dt > 0, next_v_b must differ slightly from v_b + dv_b
    # (re-projected into the NEW root frame), while keeping the same speed magnitude.
    next_v_norm = next_rep[:, 4:7].norm(dim=-1)
    expected_v_norm = (curr_rep[:, 4:7] + dv_b).norm(dim=-1)
    torch.testing.assert_close(next_v_norm, expected_v_norm, atol=1e-6, rtol=1e-6)
    assert next_rep[0, 5].item() < 0.0  # positive yaw turns world +X into negative body Y


def test_b42_differentiable_integration(api):
    rep, _ = make_rep(api, num_joints=4)
    full = make_full_state((4,), num_joints=4)
    aux = rep.extract_aux_state(full).detach().requires_grad_(True)
    curr_rep = rep.represent(full).detach().requires_grad_(True)
    pred = torch.randn(4, rep.prediction_dim, requires_grad=True)

    next_aux, next_rep = rep.apply_prediction(aux, curr_rep, pred, dt=0.02)
    loss = next_aux.pow(2).sum() + next_rep.pow(2).sum()
    loss.backward()

    for t in (aux, curr_rep, pred):
        assert t.grad is not None and torch.isfinite(t.grad).all()
        assert t.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# B4.3 — reconstruct_full_state, loss_blocks, joint_state, compute_wm_obs
# ---------------------------------------------------------------------------


def test_b43_reconstruct_round_trip(api):
    rep, _ = make_rep(api, num_joints=7)
    full = make_full_state((10,), num_joints=7)
    aux = rep.extract_aux_state(full)
    r = rep.represent(full)
    rebuilt = rep.reconstruct_full_state(aux, r)
    assert rebuilt.shape == full.shape
    torch.testing.assert_close(rebuilt, full, atol=1e-5, rtol=1e-5)


def test_b43_loss_blocks_and_rotation_scaling(api):
    rep, _ = make_rep(api, num_joints=4)
    theta = 0.25
    aux_id = torch.tensor([[0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]])
    aux_rot = torch.cat([torch.tensor([[0.0, 0.0, 0.8]]), yaw_quat(theta, 1)], dim=-1)
    r = torch.zeros(1, rep.rep_state_dim)

    b_id = rep.loss_blocks(r, aux_id)
    b_rot = rep.loss_blocks(r, aux_rot)
    assert set(b_id.keys()) == {"root_pos", "root_ori", "joint_pos", "joint_vel"}
    assert b_id["root_pos"].shape == (1, 3)
    assert b_id["root_ori"].shape == (1, 9)
    assert b_id["joint_pos"].shape == (1, 4)
    assert b_id["joint_vel"].shape == (1, 4)

    # 0.5 * ||R(theta) - I||_F^2 == 2 * (1 - cos(theta))
    sq_diff = (b_rot["root_ori"] - b_id["root_ori"]).pow(2).sum()
    expected = torch.tensor(2.0 * (1.0 - math.cos(theta)))
    torch.testing.assert_close(sq_diff, expected, atol=1e-6, rtol=1e-6)


def test_b43_joint_state_and_compute_wm_obs(api):
    rep, default_q = make_rep(api, num_joints=4)
    full = make_full_state((5,), num_joints=4)
    r = rep.represent(full).detach().requires_grad_(True)
    js = rep.joint_state(r)
    assert js.shape == (5, 8)
    torch.testing.assert_close(js[:, :4], r[:, 10:14])
    torch.testing.assert_close(js[:, 4:], r[:, 14:18])

    last_act = torch.randn(5, 4, requires_grad=True)
    sim_ctx = torch.randn(5, 6)
    wm_obs = rep.compute_wm_obs(r, js, last_act, sim_ctx)
    assert wm_obs.shape == (5, 3 + 3 + 4 + 4 + 4)
    torch.testing.assert_close(wm_obs[:, 0:3], r[:, 1:4])
    torch.testing.assert_close(wm_obs[:, 3:6], r[:, 7:10])
    torch.testing.assert_close(wm_obs[:, 6:10], r[:, 10:14] - default_q)
    torch.testing.assert_close(wm_obs[:, 10:14], r[:, 14:18])
    torch.testing.assert_close(wm_obs[:, 14:18], last_act)

    wm_obs.sum().backward()
    assert r.grad is not None and r.grad.abs().sum() > 0
    assert last_act.grad is not None and last_act.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# B4.4 — Dynamics.__init__, proc, normalizers
# ---------------------------------------------------------------------------


def test_b44_init_buffers_and_normalizers(api):
    rep, dyn, scale, offset = make_dynamics(api, num_joints=4, sim_ctx_dim=6, hidden_dims=(32, 16))
    assert dyn.num_rep_state == rep.rep_state_dim == 18
    assert dyn.num_actions == 4
    assert math.isclose(dyn.dt, 0.02)
    assert dyn.mlp[0].in_features == 18 + 4 + 6
    assert dyn.mlp[-1].out_features == rep.prediction_dim == 10

    # action_scale and action_offset must be buffers (not parameters) and cloned.
    param_names = {n for n, _ in dyn.named_parameters()}
    buffer_names = {n for n, _ in dyn.named_buffers()}
    assert "action_scale" in buffer_names and "action_scale" not in param_names
    assert "action_offset" in buffer_names and "action_offset" not in param_names

    orig_scale = scale.clone()
    scale.fill_(999.0)
    torch.testing.assert_close(dyn.action_scale, orig_scale)

    norms = dyn.normalizers()
    assert len(norms) == 2
    assert norms[0] is dyn.state_normalizer
    assert norms[1] is dyn.action_normalizer


def test_b44_proc_mapping(api):
    _, dyn, scale, offset = make_dynamics(api, num_joints=5)
    a2 = torch.randn(8, 5)
    torch.testing.assert_close(dyn.proc(a2), a2 * scale + offset)
    a3 = torch.randn(4, 7, 5)
    torch.testing.assert_close(dyn.proc(a3), a3 * scale + offset)


# ---------------------------------------------------------------------------
# B4.5 — Dynamics.forward
# ---------------------------------------------------------------------------


def test_b45_forward_shapes_and_normalization(api):
    rep, dyn, _, _ = make_dynamics(api, num_joints=4, sim_ctx_dim=6)
    full = make_full_state((8,), num_joints=4)
    aux = rep.extract_aux_state(full)
    r = rep.represent(full)
    a = torch.randn(8, 4)
    ctx = torch.randn(8, 6)

    next_aux, next_rep = dyn(r, a, aux, ctx)
    assert next_aux.shape == (8, 7)
    assert next_rep.shape == (8, 18)
    assert torch.isfinite(next_aux).all() and torch.isfinite(next_rep).all()
    torch.testing.assert_close(next_aux[:, 3:7].norm(dim=-1), torch.ones(8), atol=1e-5, rtol=1e-5)

    # Forward must not mutate normalizer statistics.
    assert dyn.state_normalizer.count.item() == 0
    assert dyn.action_normalizer.count.item() == 0

    # Updating normalizers must change forward output.
    dyn.train()
    dyn.state_normalizer.update(r + 5.0)
    dyn.action_normalizer.update(dyn.proc(a) - 3.0)
    next_aux2, next_rep2 = dyn(r, a, aux, ctx)
    assert not torch.allclose(next_rep2, next_rep)


def test_b45_forward_gradients_and_frozen_model_input_grads(api):
    rep, dyn, _, _ = make_dynamics(api, num_joints=4, sim_ctx_dim=6)
    full = make_full_state((4,), num_joints=4)

    # 1) Unfrozen (B5 WM training mode): grads flow to weights and inputs.
    aux = rep.extract_aux_state(full).detach().requires_grad_(True)
    r = rep.represent(full).detach().requires_grad_(True)
    a = torch.randn(4, 4, requires_grad=True)
    ctx = torch.randn(4, 6, requires_grad=True)

    next_aux, next_rep = dyn(r, a, aux, ctx)
    (next_aux.pow(2).sum() + next_rep.pow(2).sum()).backward()
    for t in (aux, r, a, ctx):
        assert t.grad is not None and t.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in dyn.mlp.parameters())

    # 2) Frozen weights (B8 Actor BPTT mode): model params get NO grad, but action & state DO!
    dyn.zero_grad(set_to_none=True)
    dyn.requires_grad_(False)
    r2 = rep.represent(full).detach().requires_grad_(True)
    a2 = torch.randn(4, 4, requires_grad=True)
    aux2 = rep.extract_aux_state(full).detach()
    ctx2 = torch.randn(4, 6)

    _, next_rep2 = dyn(r2, a2, aux2, ctx2)
    next_rep2.pow(2).sum().backward()
    assert a2.grad is not None and a2.grad.abs().sum() > 0
    assert r2.grad is not None and r2.grad.abs().sum() > 0
    assert all(p.grad is None for p in dyn.parameters())


# ---------------------------------------------------------------------------
# B4.6 — Integration with B1 ReplayBuffer, B2 Actor, b0.pt, and official WMLearner
# ---------------------------------------------------------------------------


def test_b46_real_b0_round_trip_and_autoregressive_rollout(api):
    from replay_buffer import FieldSpec, ReplayBuffer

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

    window = buf.sample(sequence_length=8, batch_size=16)
    rep, dyn, _, _ = make_dynamics(api, num_joints=29, sim_ctx_dim=33, hidden_dims=(64, 64))

    # Round-trip on real 71-D G1 states.
    aux_all = rep.extract_aux_state(window["state"])
    rep_all = rep.represent(window["state"])
    rebuilt = rep.reconstruct_full_state(aux_all, rep_all)
    torch.testing.assert_close(rebuilt, window["state"], atol=1e-4, rtol=1e-4)

    # 7-step autoregressive rollout on logged actions (B5 preview).
    curr_aux = aux_all[:, 0]
    curr_rep = rep_all[:, 0]
    sim_ctx = window["sim_ctx"][:, 0]
    preds = []
    for k in range(7):
        curr_aux, curr_rep = dyn(curr_rep, window["action"][:, k], curr_aux, sim_ctx)
        preds.append(curr_rep)
    stacked = torch.stack(preds, dim=1)
    assert stacked.shape == (16, 7, 68)
    assert torch.isfinite(stacked).all()


def test_b46_differentiable_imagination_with_b2_actor(api):
    from actor import MultiEncoderAE

    rep, dyn, _, _ = make_dynamics(api, num_joints=29, sim_ctx_dim=33, hidden_dims=(64, 64))
    specs = [TaskSpec(name="motion", goal_dim=32, extract_training_goal=lambda *a: torch.zeros(1))]
    actor = MultiEncoderAE(
        obs_dim=93,
        action_dim=29,
        task_specs=specs,
        slot_mix={"motion": 1.0},
        latent_dim=16,
        hidden_dims=(32, 32),
        latent_bc_weight=0.0,
        history_length=1,
    )

    # Freeze world model parameters while keeping input/output differentiability (B6/B8 core!).
    dyn.eval()
    dyn.requires_grad_(False)

    full0 = make_full_state((4,), num_joints=29)
    aux = rep.extract_aux_state(full0)
    r = rep.represent(full0)
    last_action = torch.zeros(4, 29)
    sim_ctx = torch.randn(4, 33)

    for _ in range(4):
        js = rep.joint_state(r)
        sensor = rep.compute_wm_obs(r, js, last_action, sim_ctx)
        obs_td = build_actor_obs_td({"motion": torch.randn(4, 32)}, sensor.unsqueeze(1))
        action = actor(obs_td)
        aux, r = dyn(r, action, aux, sim_ctx)
        last_action = action

    # Differentiate final imagined state back through 4 steps of frozen Dynamics into Actor!
    r.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.decoder.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in actor.encoders["motion"].parameters()
    )
    assert all(p.grad is None for p in dyn.parameters())


def test_b46_official_wm_learner_normalization(api):
    from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg

    rep, dyn, _, _ = make_dynamics(api, num_joints=29, sim_ctx_dim=33, hidden_dims=(32, 32))
    learner = WorldModelLearner(dyn, rep, WorldModelLearnerCfg(batch_size=8, num_batches=1), device="cpu")
    states = make_full_state((6,), num_joints=29)
    actions = torch.randn(6, 29)

    learner.update_normalization(states, actions)
    assert dyn.state_normalizer.count.item() == 6
    assert dyn.action_normalizer.count.item() == 6
    assert not dyn.state_normalizer.training
    assert not dyn.action_normalizer.training
