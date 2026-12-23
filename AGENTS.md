# Instructions for Gemini and other coding assistants

## Current handoff · 2026-12-23

The learner is implementing SuperMimic from scratch. Pause after the A1–A4 review. Do not generate A5 until requested. This note supersedes the old milestones in Environment.md and CollectData.md. Those files remain background references. At review time the Python files were local and untracked. Check the actual working tree before assuming the latest code is available in GitHub or Colab.

Explain in Chinese with English API names. The learner knows Python, C++, ML and RL fundamentals and is new to MuJoCo and complete RL implementations. The learner writes the code. Gemini helps with frequent implementation questions, tensor shapes and debugging. Codex explains the paper, tests code, reviews correctness and suggests improvements. Keep review separate from source edits unless asked to implement. The learner can explicitly delegate specific functions as with SLERP.

When asked for an assignment, give one complete assignment in chat, with typed prototypes, data layout, units, logic and concrete checks before moving on. For unfamiliar APIs like MuJoCo, spell out initialization, stored variables, mutation, return values and ordered steps. Keep NumPy, pandas, pathlib and Torch guidance concise. Avoid redundant defensive checks. Prefer focused tests for fixed configuration assumptions. Keep credentials, assets, clips and checkpoints out of Git.

## Interfaces and review

- A1–A2 in motion.py read LAFAN1 G1 clips (30 Hz, float64, 36 columns), sample a clip and start, and interpolate poses. get_pose_at_time converts XYZW to MuJoCo WXYZ after interpolation. get_goal returns ten future poses (10, 36) at 20 ms intervals.
- A3 in sim.py uses G1sim with compute_velocity, get_state, reset and step. Snapshots contain copied qpos (36,), qvel (35,) and time. The corrected source passed reset and 50 control steps in 1 s with the local G1 scene, ten 2 ms substeps per control step.
- A4 in environment.py uses MotionTrackingEnv. Use **action_to_control(action)** for Task 4.7. The learner calls this actiontocontrol. It maps normalized executed actions to 29 joint targets in radians using default_qpos + action_scale * action. Scale 0.25 is provisional. Store the noisy normalized action in previous_action before building the next observation. Clear it before the first observation of each episode.
- Observation order is relative joint positions (29), joint velocities (29), local pelvis angular velocity (3), local unit gravity (3), previous executed action (29). History is oldest to newest, default (10, 93), initialized by repeating the first observation.
- The reviewed A4 source passed gravity and control conversion but stopped at get_observation. Use self.sim.data, subtract default_qpos, honor history_length in allocation and np.repeat, fix updata_history to update_history and add noise to the action array instead of its copy method. Recheck current files before repeating these findings.
- Only a temporary in-memory correction passed all four 50-step runs (first and sampled starts, history lengths 10 and 3, seed 42, zero policy with Gaussian exploration). The learner's Python files were unchanged. This verifies the data path only. No learned controller or tracking performance has been demonstrated.

## Method to preserve

Use SuperMimic v3 Fig. 2, Eqs. 1–3 and Algorithm A.1. Tracking clips provide goals. They do not contain executed simulator controls. One iteration has three phases.

1. Collect physics transitions with the current policy. Record executed actions, including any noise. Preserve episode boundaries, goal time, history and context.
2. Fit shared deterministic dynamics on consecutive logged actions starting at one recorded state. Feed predictions back for k = 8 steps.
3. Start from replay, generate fresh policy actions in the frozen world model for H = 32 steps, and differentiate survival-weighted return plus a terminal critic value through the model. Retain input gradients. Fit the critic separately on fixed imagined lambda-return targets. MuJoCo provides data and evaluation, outside this gradient path.

Start with one CPU simulation and a walking clip. Later verify improvement across multiple clips. Defer GPU tuning, full datasets, velocity interfaces and deployment. Record changes to noise, resets, gains and network sizes.
