from pathlib import Path
import pytest
import torch
from tensordict import TensorDict


@pytest.fixture
def api(request):
    if request.config.getoption("--reference"):
        import supermimic.replay_buffer as module
    else:
        import replay_buffer as module
    torch.manual_seed(73)
    return module


def build(api, capacity=5, n=2):
    f = api.FieldSpec
    return api.ReplayBuffer(
        schema={
            "x": f(1),
            "terminated": f(dtype=torch.bool),
            "truncated": f(dtype=torch.bool),
        },
        buffer_size=capacity,
        num_envs=n,
        device="cpu",
    )


def row(t, end=(), cut=(), n=2):
    return TensorDict(
        {
            "x": (100 * torch.arange(n) + t).float()[:, None],
            "terminated": torch.tensor([i in end for i in range(n)]),
            "truncated": torch.tensor([i in cut for i in range(n)]),
        },
        batch_size=[n],
    )


def test_b11_shape(api):
    assert api.FieldSpec().shape(2, 7) == (2, 7)
    assert api.FieldSpec(1).shape(2, 7) == (2, 7, 1)
    assert api.FieldSpec(29).shape(2, 7) == (2, 7, 29)
    assert api.FieldSpec().dtype == torch.float32


def test_b12_empty(api):
    b = build(api)
    assert b.num_transitions == b._step == 0
    assert b._storage.batch_size == (2, 5)
    assert b._storage["terminated"].dtype == torch.bool
    assert b._storage["x"].shape == (2, 5, 1)
    assert not b._storage["x"].any()
    for missing in ("terminated", "truncated"):
        with pytest.raises(ValueError):
            api.ReplayBuffer({missing: api.FieldSpec(dtype=torch.bool)}, 5, 2)


def test_b13_wrap_snapshot(api):
    b = build(api, 3)
    for t in range(5):
        td = row(t, end=(0,) if t == 0 else ())
        b.insert(td)
        td["x"].fill_(-1)
    assert (b.num_transitions, b._step) == (3, 2)
    assert b._storage["x"].squeeze(-1).tolist() == [[3, 4, 2], [103, 104, 102]]
    assert not b._storage["terminated"].any()


def test_b13_reject_invalid(api):
    b = build(api)
    for bad in (row(0, n=1), row(0).exclude("x"), row(0).set("extra", torch.zeros(2))):
        with pytest.raises(ValueError):
            b.insert(bad)
        assert b.num_transitions == b._step == 0


def test_b14_errors(api):
    b = build(api)
    with pytest.raises(ValueError):
        b.sample(6, 1)
    with pytest.raises(RuntimeError):
        b.sample(1, 2)
    b.insert(row(0, end=(0, 1)))
    b.insert(row(1))
    with pytest.raises(RuntimeError):
        b.sample(2, 8)


def test_b14_wrap(api):
    b = build(api)
    for t in range(8):
        b.insert(row(t))
    w = b.sample(3, 512)
    assert w.batch_size == (512, 3)
    assert (w["x"].diff(dim=1) == 1).all()
    assert set(w["x"][:, 0, 0].tolist()) == {3, 4, 5, 103, 104, 105}
    w["x"].zero_()
    assert (b._storage["x"] > 0).all()


@pytest.mark.parametrize("flag", ["end", "cut"])
def test_b14_boundaries(api, flag):
    b = build(api)
    for t in range(4):
        b.insert(row(t, **{flag: (0, 1) if t == 2 else (1,)}))
    w = b.sample(3, 32)
    assert (w["x"][:, :, 0] == torch.tensor([0, 1, 2])).all()


def test_b14_env_balance(api):
    b = build(api, 10)
    for t in range(10):
        b.insert(row(t, end=(0,) if t >= 1 else ()))
    x = b.sample(2, 4096)["x"][:, 0, 0]
    assert 0.45 < (x == 0).float().mean() < 0.55
    counts = torch.bincount(x[x >= 100].long() - 100, minlength=9)
    assert len(counts) == 9 and (counts > 140).all() and (counts < 320).all()


def test_b15_empty(api):
    b = build(api)
    with pytest.raises(RuntimeError):
        b.sample_causal(2, 1)
    with pytest.raises(ValueError):
        b.sample_causal(6, 1)


@pytest.mark.parametrize("flag", ["end", "cut"])
@pytest.mark.parametrize("offset", [0, 4])
def test_b15_history(api, flag, offset):
    b = build(api, 5, 1)
    for t in range(5 + offset):
        b.insert(row(t, n=1, **{flag: (0,) if t == offset + 1 else ()}))
    w, pad = b.sample_causal(4, 1024)
    assert w.batch_size == pad.shape == (1024, 4)
    assert pad.dtype == torch.bool
    x = w["x"][:, :, 0] - offset
    expected = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 0, 1], [2, 2, 2, 2], [2, 2, 2, 3], [2, 2, 3, 4]]
    )
    current = x[:, -1].long()
    assert set(current.tolist()) == set(range(5))
    assert (x == expected[current]).all()
    assert (pad.sum(1) == torch.tensor([3, 2, 3, 2, 1])[current]).all()
    assert (pad[:, 1:].int() <= pad[:, :-1].int()).all()


def test_b15_warmup(api):
    b = build(api)
    b.insert(row(7))
    w, pad = b.sample_causal(5, 128)
    assert pad[:, :-1].all() and not pad[:, -1].any()
    assert (w["x"].diff(dim=1) == 0).all()
    assert set(w["x"][:, -1, 0].tolist()) == {7, 107}


def test_b16_physics(api):
    path = Path(__file__).resolve().parents[1] / "data/b0.pt"
    assert path.exists(), "Run infrastructure/b0.py first"
    d = torch.load(path, map_location="cpu", weights_only=True)
    td = TensorDict(d, batch_size=[2, 64])
    schema = {
        k: api.FieldSpec(v.size(-1) if v.ndim == 3 else 0, v.dtype)
        for k, v in d.items()
    }
    b = api.ReplayBuffer(schema, 64, 2)
    for t in range(64):
        b.insert(td[:, t])
    w = b.sample(8, 128)
    assert w.batch_size == (128, 8)
    assert set(w.keys()) == set(d)
    assert not (w["terminated"] | w["truncated"])[:, :-1].any()
    assert (w["motion_time"].diff(dim=1) == 1).all()
    torch.testing.assert_close(w["prev_action"][:, 1:], w["action"][:, :-1])
    matches = (w["state"][:, 0, None, :] == d["state"].flatten(0, 1)).all(-1)
    assert matches.any(1).all()
    idx = matches.long().argmax(1)
    for k in d:
        torch.testing.assert_close(
            w[k], d[k][(idx // 64)[:, None], (idx % 64)[:, None] + torch.arange(8)]
        )


def test_b14_singleton_all_done(api):
    b = build(api, 1)
    b.insert(row(5, end=(0,), cut=(1,)))
    w = b.sample(1, 128)
    assert w.batch_size == (128, 1)
    assert set(w["x"].flatten().tolist()) == {5, 105}
    assert (w["terminated"] | w["truncated"]).all()


def test_b15_current_distribution(api):
    b = build(api, 6, 1)
    for t in range(4):
        b.insert(row(t, n=1, end=(0,) if t == 0 else ()))
    for length in (1, 6):
        w, pad = b.sample_causal(length, 4096)
        x = w["x"][:, -1, 0].long()
        assert set(x.tolist()) == set(range(4))
        assert (torch.bincount(x) - 1024).abs().max() < 160
        assert not pad[:, -1].any()


@pytest.mark.parametrize("history", [1, 4])
def test_b16_official_start(api, history):
    from supermimic.envs.world_model_env import sample_start

    data = torch.load(
        Path(__file__).resolve().parents[1] / "data/b0.pt",
        map_location="cpu",
        weights_only=True,
    )
    if history == 1:
        data.pop("actor_obs")
    td = TensorDict(data, batch_size=[2, 64])
    schema = {
        k: api.FieldSpec(v.shape[-1] if v.ndim == 3 else 0, v.dtype)
        for k, v in td.items()
    }
    b = api.ReplayBuffer(schema, 8, 2)
    b.insert(td[:, 0])
    start = sample_start(b, history_length=history, batch_size=16)
    assert start.batch_size == (16,)
    assert start["state"].shape == (16, 71)
    if history == 1:
        assert "sensor_window" not in start and "pad_mask" not in start
    else:
        assert start["sensor_window"].shape == (16, 4, 93)
        torch.testing.assert_close(
            start["sensor_window"], start["actor_obs"][:, None].expand(-1, 4, -1)
        )
        assert start["pad_mask"][:, :-1].all()
        assert not start["pad_mask"][:, -1].any()
    assert set(b._storage.keys()) == set(data)
