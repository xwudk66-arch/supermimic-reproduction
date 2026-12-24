# SuperMimic core algorithm reproduction

## Approved scope · 2026-12-24
The B series replaces A1–A6. Retire the custom simulator. Target Level 2, improving tracking across a few clips using one shared model and policy. Begin with GenCoord G1. Local development and later cloud training.
Codex owns B0, API guidance, assignment design, tests and review. The learner writes B1–B10. Gemini helps debug. Never provide the solution unless asked. Mirror the sibling HybridRobotics/supermimic architecture and mjlab_research dependency. Reuse task physics, assets, motion processing, sensors, tracking functions, logging and engineering. Keep differentiable imagination learner-owned.
B0 verify real transitions and save a small fixture before B1. B1 replay, B2 actor, B3 collection, B4 deterministic dynamics, B5 autoregressive fitting on logged actions (k=8), B6 differentiable imagination with fresh actions (H=32), B7 critic and fixed lambda returns, B8 actor gradients through frozen models, B9 online alternating loop, B10 simulator evaluation. Follow paper v3 Fig. 2, Eqs. 1–3 and Algorithm A.1. Document upstream differences.
For every subtask using a framework API, explain imports, object creation, exact call, returns, devices, side effects, auto-reset, timing and how to inspect real data. Identify the upstream file and symbol. Give small API examples without implementing the algorithm.
## How to teach

- Explain in Chinese with English API names. The learner knows Python, C++, ML and RL fundamentals and is new to MuJoCo and end-to-end RL projects.
- Deliver one complete assignment in chat when requested. For each function, explain why it exists, give a typed prototype, define every input and output including shapes, units, frames of reference and time indices, and state what the function may mutate. Explain formulas and why each term matters before suggesting APIs.
- Leave implementation choices to the learner. Explain unfamiliar MuJoCo operations, aliasing or timing dependencies step by step when needed. Keep routine NumPy, pandas, pathlib and Torch guidance concise.
- Include numerical examples, isolated tests, edge cases and integration checks. Explain the cost of a missing guard. Check external inputs and prevent silent corruption at episode boundaries. Test fixed assumptions without repeating checks in every helper.
- Report saved-source tests separately from exploratory in-memory fixes. Keep credentials, assets, clips, checkpoints and unrelated files out of Git.

## B0 verified and B1 issued · 2026-12-24
Use ../supermimic/.venv/Scripts/python.exe on Windows. README.md pins both sibling revisions. CPU only tested, two GenCoord G1 environments x 64 steps, 50 Hz. data/b0.pt stays local. The B1 scaffold is intentionally unimplemented. See assignments/B1.md. Run python -m pytest tests -q for the learner. --reference tests the official implementation only (20 passed). Follow the upstream replay_buffer.py interfaces. The default runner uses rep_state and history_length=1. The fixture also retains actor_obs for the optional proprio history path. Do not infer eight state transitions from eight rows.
Deliver each assignment in full, including every subtask, before the learner begins. Include runnable API exercises, hand-worked examples, per-task tests, and an upstream integration check. B1.6 verifies sample_start for both single-frame and padded history inputs.
