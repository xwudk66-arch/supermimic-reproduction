from pathlib import Path

import torch

from evaluate import compare_imagined_vs_simulated, evaluate_policy_in_sim
from policy_learner import ActorCriticPolicyLearnerCfg
from train import Ratio, SuperMimicTrainCfg, SuperMimicTrainer
from wm_learner import WorldModelLearnerCfg


def test_b91_ratio_schedule():
    r = Ratio(0.5)
    counts = [r(step) for step in range(7)]
    # Step 0 triggers 1, then +1 every 2 steps -> total 4 over 7 steps.
    assert counts[0] == 1
    assert sum(counts) == 4


def test_b92_end_to_end_online_training_and_b10_evaluation(tmp_path: Path):
    cfg = SuperMimicTrainCfg(
        num_envs=2,
        buffer_size=64,
        actor_obs_mode="rep_state",
        history_length=1,
        action_noise_std=0.1,
        dynamics_hidden_dims=(64, 64),
        actor_hidden_dims=(64, 32),
        critic_hidden_dims=(64, 32),
        wm=WorldModelLearnerCfg(lr=1e-3, num_batches=1, batch_size=8, horizon=8),
        policy=ActorCriticPolicyLearnerCfg(
            lr=5e-4,
            num_batches=1,
            batch_size=8,
            horizon=6,
            gamma=0.99,
            lam=0.95,
            critic_epochs=2,
            critic_minibatches=2,
        ),
        max_iterations=12,
        updates_per_step=1.0,
        log_interval=6,
        device="cpu",
        seed=42,
    )

    trainer = SuperMimicTrainer(cfg)
    try:
        # 1) Pre-training deterministic simulator evaluation (B10)
        eval_before = evaluate_policy_in_sim(
            trainer.env,
            trainer.actor,
            trainer.representation,
            trainer.task_specs,
            num_steps=16,
            history_length=1,
            device="cpu",
        )
        assert 0.0 <= eval_before["early_failure_rate"] <= 1.0
        assert eval_before["mean_steps_survived"] >= 1.0

        # Snapshot initial weights to prove ALL THREE networks actually train!
        wm_init = [p.detach().clone() for p in trainer.dynamics.parameters()]
        actor_init = [p.detach().clone() for p in trainer.actor.parameters()]
        critic_init = [p.detach().clone() for p in trainer.critic.parameters()]

        # 2) Run full Algorithm A.1 alternating training loop (B9)
        history = trainer.train(max_iterations=12)
        assert len(history) == 12
        trained_steps = [h for h in history if "Loss/state" in h and "Policy/reward" in h]
        assert len(trained_steps) >= 3
        for rec in trained_steps:
            assert torch.isfinite(torch.tensor(rec["Loss/state"]))
            assert torch.isfinite(torch.tensor(rec["Policy/reward"]))
            assert torch.isfinite(torch.tensor(rec["Policy/value_function"]))

        assert any(
            not torch.allclose(a, b)
            for a, b in zip(wm_init, trainer.dynamics.parameters(), strict=True)
        )
        assert any(
            not torch.allclose(a, b)
            for a, b in zip(actor_init, trainer.actor.parameters(), strict=True)
        )
        assert any(
            not torch.allclose(a, b)
            for a, b in zip(critic_init, trainer.critic.parameters(), strict=True)
        )

        # 3) Checkpoint save check
        ckpt = trainer.save_checkpoint(tmp_path / "ckpt.pt")
        loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert set(loaded.keys()) == {"dynamics", "actor", "critic", "sim_context"}

        # 4) Post-training deterministic evaluation + imagined vs simulated comparison (B10)
        eval_after = evaluate_policy_in_sim(
            trainer.env,
            trainer.actor,
            trainer.representation,
            trainer.task_specs,
            num_steps=16,
            history_length=1,
            device="cpu",
        )
        assert torch.isfinite(torch.tensor(eval_after["normalized_return"]))

        gap = compare_imagined_vs_simulated(
            trainer.env,
            trainer.wm_env,
            trainer.actor,
            trainer.representation,
            trainer.sim_context,
            trainer.task_specs,
            horizon=6,
            device="cpu",
        )
        assert torch.isfinite(torch.tensor(gap["sim_return"]))
        assert torch.isfinite(torch.tensor(gap["imagined_return"]))
        assert gap["state_mse"] >= 0.0
    finally:
        trainer.close()
