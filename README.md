# SuperMimic Core Algorithm Reproduction

Independent from-scratch reproduction of the core model-based reinforcement learning algorithm in:

> **SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model**  
> Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath (UC Berkeley, arXiv:2610.28480v3)

This repository implements the complete **B1–B10 learning algorithm stack** from scratch—Replay Buffer, Multi-Encoder Actor, Vectorized Data Collector, Generalized-Coordinate Representation & Deterministic Dynamics World Model, Multi-Step Autoregressive World Model Learner (Eq. 1), Differentiable Imagination Environment, Critic & GAE $\lambda$-Return (Eq. 3), Analytic BPTT Actor Optimization (Eq. 2), 1-GPU / 2-GPU DDP Alternating Training Loop (Algorithm A.1), and Strict Paper Appendix F.1 Evaluator—while cleanly reusing the upstream Unitree G1 MuJoCo Warp physics environment and task infrastructure from [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic) and [`HybridRobotics/mjlab_research`](https://github.com/HybridRobotics/mjlab_research).

---

## Key Results (2× RTX 4090 48 GB)

All evaluations follow **Paper Appendix F.1** strictly: deterministic physics (`play=True`), foot friction fixed to `1.0`, zero domain randomization, zero initial pose/velocity/sensor/action noise, every clip rolled out once from **exact frame 0** until `motion_end` (success) or training termination (`|e_{p,z}| > 0.25 m` or `e_tilt > 0.8`).

### 1. LAFAN1 Full 40-Clip Benchmark (441,140 frames @ 50 Hz = 2.451 hours)

![LAFAN1 40-clip strict Appendix F.1 normalized return and zero-fall coverage](assets/fig1_lafan1_benchmark.png)

| Run / Reference | Hardware | Obs Mode & History | Scale (Envs / Policy Batch / WM) | Pure Train Time | Strict Normalized Return (Clip-Mean / Frame-Weighted) | Zero-Fall Clips Passed | Mean Completion | WM 8-Step `Loss/state` | 8-Step Imagined vs. Sim Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ours — Single `walk.npz`** (3k iters) | 1× RTX 4090 48 GB | `rep_state` (`H=1`) | 2048 / 2048 / 8×1024 | ~0.37 h (32.6m total) | **`0.8761`** | **`1 / 1`** (`0` failed) | **`100.0%`** | `0.0132` | `0.0129` |
| **Ours — LAFAN1 1-GPU** (15k iters, early cosine decay) | 1× RTX 4090 48 GB | `rep_state` (`H=1`) | 2048 / 2048 / 8×2048 | 1.10 h (1.57h total) | **`0.7054`** | **`29 / 40`** (`11` failed) | `87.2%` | `0.0297` | `0.0233` |
| **Ours — LAFAN1 2-GPU DDP (`rep_state`)** (25k iters) | 2× RTX 4090 48 GB | `rep_state` (`H=1`, upstream repo default) | 4096 / 4096 / 10×2048 | 2.37 h (3.03h total) | **`0.9307`** / `0.9322` | **`40 / 40`** (`0` failed) | **`100.0%`** | `0.0127` | `0.0142` |
| **Ours — LAFAN1 2-GPU DDP (`proprio H=10`)** (20k iters, **strict Paper App. A**) | 2× RTX 4090 48 GB | `proprio` (93-D, **`H=10`**, noise $\eta_t$, **zero privileged root height/vel**) | 4096 / 4096 / 10×2048 | 2.16 h (2.64h total) | **`0.8084`** / `0.8103` | **`39 / 40`** (`1` failed @ 94.0%) | **`99.85%`** | `0.0164` | **`0.0081`** |
| *Published Ref — Paper SuperMimic (Fig. 4a)* | *1× H100 80 GB* | *`proprio` (`H=10`)* | *4096 / 4096 / 10×2048* | *1.2 h (to 0.82)* | *`0.82` target (~`0.88–0.90` sat.)* | *—* | *—* | *`0.007–0.011`* | *—* |
| *Published Ref — Paper PPO-Sim (Fig. 4a)* | *1 / 4 / 8× H100* | *`proprio` (`H=10`)* | *8192 / GPU* | *18.0 h* | *`0.60` / `0.70` / `0.72`* | *—* | *—* | *N/A* | *N/A* |

> **Methodological Transparency Note:**  
> 1. **Controlled `rep_state` vs. `proprio (H=10)` ablation:** Official `SuperMimicRunnerCfg` defaults to `actor_obs="rep_state", history_length=1` (which exposes noise-free root height $z$ and body linear velocity $v_b$), whereas Paper Appendix A deploys pure onboard proprioception (`proprio`, 93-D, `history_length=10`, uniform sensor noise $\eta_t$). We trained **both** under identical 2× RTX 4090 DDP Table A.5 scale: `rep_state (H=1)` reaches **`0.9307` (`40/40` zero-fall)** and strict zero-privilege `proprio (H=10)` reaches **`0.8084` (`39/40` zero-fall, `99.85%` completion)**.  
> 2. **Published PPO-Sim reference:** Paper Fig. 4(a)'s `PPO-Sim` curves required 18 hours on 1–8× H100 GPUs and are explicitly marked as **published literature references (non-matched hardware)** rather than same-machine runs (an attempted <2 h local PPO-Sim test was omitted to avoid presenting an under-budget or uncalibrated baseline).  
> 3. **Provenance:** Raw JSONL training logs and per-clip JSON evaluations for all 4 runs are committed in [`results/`](results/) and figures are reproducibly generated via [`scripts/generate_figures.py`](scripts/generate_figures.py) using the [`K-Dense-AI/claude-scientific-skills`](https://github.com/K-Dense-AI/claude-scientific-skills) `scientific-visualization` skill (WCAG 2.2 audited Okabe-Ito-on-white palette).

### 2. Per-Clip Breakdown Across All 40 LAFAN1 Motions

![Per-clip strict Appendix F.1 normalized return across all 40 LAFAN1 clips](assets/fig2_per_clip_comparison.png)

- **`rep_state (H=1)` (2× 4090 DDP):** `0 / 40` failures, `100.0%` completion across every single motion family (walk, run, sprint, jumps, fight, fallAndGetUp, dance); hardest clip `dance1_subject2` scores `0.8747`, best clip `walk4_subject1` scores `0.9769`.
- **Strict `proprio (H=10)` (2× 4090 DDP):** `39 / 40` zero-fall completions (`99.85%` mean completion); every `dance`, `fallAndGetUp`, `fight`, `jumps`, `run`, and `sprint` clip finishes 100% without falling. The sole termination occurs on `walk2_subject4` at **94.0%** completion (`norm_ret = 0.7931`).

### 3. World Model Convergence & Single-Clip Verification (`walk.npz`)

![World model 8-step state loss across all runs and walk.npz verification](assets/fig3_world_model_and_walk.png)

---

## Architecture Boundary: What We Implemented vs. What We Reused

This project follows a strict separation between **learning algorithm ownership** and **robotics simulation infrastructure**:

### Implemented From Scratch (This Repository: B1–B10)

| Module | File | Responsibility & Core Logic |
| :--- | :--- | :--- |
| **B1 · Replay Buffer** | [`replay_buffer.py`](replay_buffer.py) | `FieldSpec` & `ReplayBuffer`: pre-allocated `(E, T, D)` circular `TensorDict` ring buffer; logical-to-physical wraparound indexing; episode-boundary-safe continuous sequence sampling `sample(L, B)` (two-stage environment-stratified sampling matching upstream); causal history recovery `sample_causal(L, B)` with leading-frame clamp padding and `pad_mask`. |
| **B2 · Actor Network** | [`actor.py`](actor.py) | `build_mlp` (`Linear -> LayerNorm -> GELU -> ... -> Linear`) & `MultiEncoderAE`: per-task goal encoders with `tanh`-bounded 32-D shared latent bottleneck, shared decoder conditioning on flattened `(B, H, obs_dim)` history, multi-task slot routing (`set_slot_mix`, `slot_ranges`), online `EmpiricalNormalization`, and optional anchor-based latent BC auxiliary loss hook. |
| **B3 · Data Collector** | [`collector.py`](collector.py) | `build_buffer_schema` & `DataCollector`: connects Actor, vectorized MuJoCo env, and ReplayBuffer; pre-step cloning against in-place simulator mutations; Gaussian action exploration noise $\epsilon_t \sim \mathcal{N}(0, 0.1^2)$ (storing the *executed* noisy action for Eq. 1); mutually exclusive `terminated` vs `truncated` split; per-env observation history ring with selective reset padding; deferred `flush_normalization()`. |
| **B4 · World Model Architecture** | [`world_model.py`](world_model.py) | `GenCoordRepresentation` (71-D full state $\leftrightarrow$ 68-D $xy$/yaw-invariant `rep_state` + 7-D `aux_state`, semi-implicit substep integration with `substep_coeff = (decimation+1)/(2*decimation) = 0.625`, world-frame forward kinematics, proprio sensor synthesis & uniform noise $\eta_t$, Bryson loss blocks) + `Dynamics` (MLP predicting 35-D velocity deltas $\Delta v_b, \Delta \omega_b, \Delta \dot{q}_j$ conditioned on normalized `rep_state`, processed PD target `proc(a)`, and 33-D `sim_ctx`). |
| **B5 · World Model Learner** | [`wm_learner.py`](wm_learner.py) | `WorldModelLearnerCfg` & `WorldModelLearner`: Eq. 1 supervised training via $k=8$-step **autoregressive rollouts** on logged actions, Bryson's rule weighted MSE (`1 / nominal_error^2` across root pos/ori and joint pos/vel), online input normalizer updates, global grad-norm clipping (`1.0`), and DDP gradient averaging. |
| **B6 · Differentiable Imagination Env** | [`imagination.py`](imagination.py) | `sample_start` & `WorldModelEnv`: builds a fully differentiable virtual rollout environment from replay starts; integrates learned `Dynamics` with analytic `tracking_reward`, differentiable sigmoid soft termination probability $\hat{d}_t = \sigma((\max(|e_{p,z}|/0.25, e_{\text{tilt}}/0.8) - 1)/\tau)$, clip-boundary clamping, and shared-noise causal history warm-start for `history_length > 1`. |
| **B7 & B8 · Critic & BPTT Actor Learner** | [`policy_learner.py`](policy_learner.py) | `gae_returns` (Paper Eq. 3 backward $\lambda$-return recursion with $\gamma=0.99, \lambda=0.95$), `BpttPolicyLearner` (Paper Eq. 2 analytic policy gradient through frozen `Dynamics` with soft survival weights $\hat{c}_{t+1} = \hat{c}_t (1 - \hat{d}_{t+1})$, global norm + element-wise `0.1` grad clipping), and `ActorCriticPolicyLearner` (frozen terminal critic bootstrap $\gamma^H \hat{c}_H V_\psi(\hat{s}_H, g_H, \xi)$ + multi-epoch minibatch GAE critic regression + DDP gradient averaging). |
| **B9 · Online Training Loop & 2-GPU DDP** | [`train.py`](train.py) | `Ratio` (UTD rate controller), `SuperMimicTrainCfg`, `make_gpu_preset` (`gpu-walk`, `gpu-lafan1`, `gpu-lafan1-ddp`, `gpu-lafan1-proprio-ddp`), and `SuperMimicTrainer`: full Algorithm A.1 3-phase alternating loop, `torchrun` multi-GPU NCCL DDP (parameter/buffer broadcast, gradient averaging, running normalizer sync across ranks), TF32, `torch.compile`, cosine LR schedule, `ReturnSampler` integration, checkpoint save/resume, and JSONL + per-clip JSON logging. |
| **B10 · Strict Evaluator & Diagnostics** | [`evaluate.py`](evaluate.py) | `evaluate_policy_in_sim`, `compare_imagined_vs_simulated` (matched-start imagined vs. real rollout to detect model exploitation, supporting arbitrary `history_length`), and `evaluate_clips_strict` (exact Paper Appendix F.1 batch full-clip deterministic benchmark from frame 0 with per-clip JSON export). |
| **Tests & Figure Pipeline** | [`tests/`](tests/), [`scripts/generate_figures.py`](scripts/generate_figures.py) | **68/68 unit & real-MuJoCo integration tests** covering B1–B10 (including reference verification against upstream modules) and reproducible publication figure generation. |

### Reused Directly From Official Upstream Infrastructure

| Layer | Upstream Source | What Is Reused |
| :--- | :--- | :--- |
| **Physics Engine & Robot Assets** | `mjlab_research` / MuJoCo Warp | Unitree G1 29-DOF XML/meshes, PD actuators (`G1_ACTION_SCALE`), GPU rigid-body simulation (`dt = 0.005 s`, `decimation = 4`, 50 Hz control). |
| **Environment & Task Config** | `supermimic.tasks.env_cfgs` (`SuperMimic-GenCoord-G1`) | `ManagerBasedRlEnv`, `RslRlVecEnvWrapper`, `MotionLoader`, `ForwardKinematics`, `MotionCommand`, observation/reward/termination managers. |
| **Analytic Helpers & Sampling** | `supermimic` & `rsl_rl` | `SimContext` (33-D DR readout: foot friction 1 + CoM offset 3 + encoder bias 29), `tracking_reward` (Table A.2 analytic kernel), `ReturnSampler` (Appendix D.1), `TaskSpec` / `make_motion_task`, `EmpiricalNormalization`, and quaternion/FK math helpers. |

---

## End-to-End Closed-Loop Data Flow & Tensor Contract

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Phase 1: Collect Real Experience (collector.py -> replay_buffer.py)        │
│   obs_t (rep_state 68+29 or proprio 93x10) + goal_t (670)                  │
│     -> Actor π_θ -> a_t + ε_t (29) -> MuJoCo Warp Env -> s_{t+1} (71)      │
│     -> Store (state, executed_action, prev_action, motion_time,            │
│               terminated, truncated, sim_ctx, [actor_obs]) into Buffer B  │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
┌────────────────────────────────────┐  ┌────────────────────────────────────┐
│ Phase 2: Fit World Model (Eq. 1)   │  │ Phase 3: Improve Actor & Critic    │
│   wm_learner.py + world_model.py   │  │   imagination.py + policy_learner  │
│                                    │  │                                    │
│ Sample k=8 continuous windows      │  │ Sample starts s_0 (+ causal hist)  │
│ Autoregressive rollout on logged   │  │ Roll H=32 steps on-policy through  │
│ actions a_{0:k-1} & sim_ctx ξ (33) │  │ FROZEN Dynamics f_ω (keep input    │
│ Minimize Bryson-weighted MSE L_WM  │  │ grads!) + analytic reward & soft   │
│ -> Update ω (averaged across GPUs) │  │ termination d̂_t + terminal V_ψ    │
│                                    │  │ -> Backprop Eq. 2 into θ (Actor)   │
│                                    │  │ -> Fit Critic ψ via Eq. 3 GAE      │
└────────────────────────────────────┘  └────────────────────────────────────┘
```

Key Unitree G1 GenCoord dimensions:
- `full_state`: **71** (`root_pos[3]`, `root_quat_wxyz[4]`, `q_j[29]`, `root_lin_vel[3]`, `root_ang_vel[3]`, `v_j[29]`)
- `rep_state`: **68** (`z[1]`, `g_b[3]`, `v_b[3]`, `w_b[3]`, `q_j[29]`, `v_j[29]`), `aux_state`: **7** (`root_pos[3]`, `root_quat[4]`)
- `prediction`: **35** ($\Delta v_b[3]$, $\Delta \omega_b[3]$, $\Delta \dot{q}_j[29]$), `action`: **29**, `sim_ctx`: **33**
- `actor_obs` (`proprio`): **93** (`projected_gravity[3]`, `base_ang_vel[3]`, `q_j - q_0[29]`, `v_j[29]`, `prev_action[29]`), stacked over `history_length = 10` $\rightarrow$ `(B, 10, 93)`
- `goal_motion`: **670** (10 future reference frames at stride 5 $\times$ 67 dims)

---

## Hardware & Environment Setup

### Verified Environments
- **Local Development & Verification:** Windows 11, Python `3.13.18`, PyTorch `2.15.0` (CPU), `pytest 9.2.0` — **68/68 tests pass in ~13 s**.
- **Cloud GPU Training:** Ubuntu Linux container, **2× NVIDIA GeForce RTX 4090 (48 GB each, 96 GB total VRAM, `sm_89`)**, 180 GB RAM, CUDA Driver `13.3`, PyTorch `2.15.0+cu132`, `warp-lang 1.19.0`, `mujoco 4.0.1`, `mujoco_warp`.

### Setup Instructions

Clone the two official sibling repositories alongside this repository:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone https://github.com/HybridRobotics/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
git clone https://github.com/xwudk66-arch/supermimic-reproduction.git

cd supermimic
uv sync --frozen
```

### Running Tests & Training

```bash
cd supermimic-reproduction

# 1. Run all 68 unit & real-MuJoCo integration tests (B1–B10)
../supermimic/.venv/bin/python -m pytest tests -v

# 2. Local CPU smoke run
../supermimic/.venv/bin/python train.py --preset smoke --iterations 40 --eval-steps 48

# 3. Single-clip walk.npz full GPU loop (1x RTX 4090)
MUJOCO_GL=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ../supermimic/.venv/bin/python -u train.py \
  --preset gpu-walk --device cuda:0 --iterations 3000 --eval-interval 500

# 4. Full LAFAN1 (40 clips) — 2x RTX 4090 DDP (rep_state H=1, Paper Table A.5 scale)
MUJOCO_GL=disabled NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ../supermimic/.venv/bin/torchrun --standalone --nproc_per_node=2 \
  train.py --preset gpu-lafan1-ddp \
  --motion-file "data/lafan1_npz/*.npz" --iterations 25000 --eval-interval 2500

# 5. Full LAFAN1 (40 clips) — 2x RTX 4090 DDP (strict Paper Appendix A proprio H=10)
MUJOCO_GL=disabled NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ../supermimic/.venv/bin/torchrun --standalone --nproc_per_node=2 \
  train.py --preset gpu-lafan1-proprio-ddp \
  --motion-file "data/lafan1_npz/*.npz" --iterations 20000 --eval-interval 2500

# 6. Regenerate all publication figures from results/
../supermimic/.venv/bin/python scripts/generate_figures.py
```

---

## Cloud Engineering Issues & Fixes Log

1. **`mjlab` `ContactSensor` vs. `torch.inference_mode()`:** Stepping `env` inside `inference_mode()` locked internal sensor history buffers as inference tensors, causing subsequent `env.reset()` calls during evaluation to raise `RuntimeError`. Fixed by using `torch.no_grad()` in [`collector.py`](collector.py) and [`evaluate.py`](evaluate.py).
2. **Headless Linux MuJoCo EGL crash (`eglQueryString` on `NoneType`):** Fixed by launching headless GPU training with `MUJOCO_GL=disabled`.
3. **48 GB VRAM OOM under single-GPU 4096-env `gpu-lafan1` (`Warp CUDA error 2`):** Solved via 2-GPU DDP splitting `2048 envs / GPU` (`4096` total), `5 WM batches / GPU` (`10×2048` total), `2048 policy batch / GPU` (`4096` total), `LR = sqrt(2) * 2e-4`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (~20.4 GB / GPU in `rep_state`, ~27.1 GB / GPU in `proprio H=10`).
4. **Premature cosine LR decay (`lr_decay_iters=15k` vs. Paper `250k`):** Identified as the primary bottleneck behind the 1-GPU run stalling at `0.7054`; aligning `lr_decay_iters=250_000` in the 2-GPU DDP presets unlocked full convergence (`0.9307` in `rep_state`, `0.8084` in `proprio H=10`).
5. **Windows CPU `torch.compile` fallback:** Guarded with `torch._dynamo.config.disable = True` on Windows CPU when no MSVC compiler / CUDA is present.
