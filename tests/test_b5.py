from pathlib import Path

import torch
from tensordict import TensorDict

from replay_buffer import FieldSpec, ReplayBuffer
from wm_learner import WorldModelLearner, WorldModelLearnerCfg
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
    return buf, data


def _make_wm(num_joints: int = 29, sim_ctx_dim: int = 33, hidden=(64, 64), lr=1e-3):
    default_q = torch.zeros(num_joints)
    rep = GenCoordRepresentation(num_joints, default_q, dt=0.02, decimation=4)
    scale = torch.full((1, num_joints), 0.25)
    offset = torch.zeros(1, num_joints)
    dyn = Dynamics(rep, num_joints, sim_ctx_dim, scale, offset, hidden_dims=hidden)
    cfg = WorldModelLearnerCfg(lr=lr, num_batches=2, batch_size=8, horizon=8)
    learner = WorldModelLearner(dyn, rep, cfg, device="cpu")
    return rep, dyn, learner


def test_b51_bryson_weights_and_loss_matches_official():
    from supermimic.learners.wm_learner import (
        WorldModelLearner as OfficialWMLearner,
        WorldModelLearnerCfg as OfficialWMCfg,
    )

    torch.manual_seed(73)
    rep, dyn, learner = _make_wm(num_joints=4, sim_ctx_dim=6, hidden=(16,))
    off_learner = OfficialWMLearner(dyn, rep, OfficialWMCfg(), device="cpu")

    assert learner.loss_group_weights == off_learner.loss_group_weights

    pred_rep = torch.randn(4, 7, rep.rep_state_dim)
    gt_rep = torch.randn(4, 7, rep.rep_state_dim)
    q1 = torch.randn(4, 7, 4)
    q1 = q1 / q1.norm(dim=-1, keepdim=True)
    q2 = torch.randn(4, 7, 4)
    q2 = q2 / q2.norm(dim=-1, keepdim=True)
    pred_aux = torch.cat([torch.randn(4, 7, 3), q1], dim=-1)
    gt_aux = torch.cat([torch.randn(4, 7, 3), q2], dim=-1)

    loss_ours, mse_ours = learner.compute_losses(pred_rep, pred_aux, gt_rep, gt_aux)
    loss_off, mse_off = off_learner._compute_losses(pred_rep, pred_aux, gt_rep, gt_aux)
    torch.testing.assert_close(loss_ours, loss_off, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mse_ours, mse_off, atol=1e-5, rtol=1e-5)


def test_b52_rollout_is_autoregressive_and_updates_normalization():
    torch.manual_seed(73)
    buf, data = _load_b0_buffer()
    rep, dyn, learner = _make_wm()

    learner.update_normalization(data["state"], data["action"])
    assert dyn.state_normalizer.count.item() == 2 * 64
    assert dyn.action_normalizer.count.item() == 2 * 64
    assert not dyn.state_normalizer.training

    window = buf.sample(sequence_length=8, batch_size=8)
    all_rep = rep.represent(window["state"])
    all_aux = rep.extract_aux_state(window["state"])
    pred_rep, pred_aux = learner.rollout(
        all_rep[:, 0], window["action"], all_aux[:, 0], window["sim_ctx"][:, 0]
    )
    assert pred_rep.shape == (8, 7, 68)
    assert pred_aux.shape == (8, 7, 7)
    assert torch.isfinite(pred_rep).all() and torch.isfinite(pred_aux).all()


def test_b53_overfit_real_b0_window_reduces_loss():
    torch.manual_seed(42)
    buf, data = _load_b0_buffer()
    rep, dyn, learner = _make_wm(hidden=(128, 128), lr=3e-3)
    learner.update_normalization(data["state"], data["action"])

    fixed_window = buf.sample(sequence_length=8, batch_size=16)
    init_diag = learner.evaluate_horizon_errors(fixed_window)
    init_loss = init_diag["mean_loss"].item()

    # Overfit a fixed real G1 physics batch for 40 gradient steps.
    logs = {}
    for _ in range(40):
        logs = learner.update([fixed_window])

    final_diag = learner.evaluate_horizon_errors(fixed_window)
    final_loss = final_diag["mean_loss"].item()
    assert set(logs.keys()) == {
        "Loss/state",
        "Loss/root_pos",
        "Loss/root_ori",
        "Loss/joint_pos",
        "Loss/joint_vel",
    }
    assert final_diag["per_step_loss"].shape == (7,)
    assert final_loss < init_loss * 0.25, f"Expected strong overfitting drop: {init_loss} -> {final_loss}"
