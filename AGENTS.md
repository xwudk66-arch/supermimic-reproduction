# Instructions for Gemini and other coding assistants

## Current handoff · 2026-12-23

Read this file and Environment.md before advising. The learner has chosen Environment as the first module. They are new to MuJoCo and still learning PyTorch for RL. They know Python, C++, basic RL and math. Explain in Chinese and keep API names in English. The private repository is the shared record. A Colab chat may need these files supplied explicitly.

The learner owns the design and writes the code. Gemini handles frequent interactive help with PyTorch, shapes, API calls, debugging and small exercises. Codex explains the paper, reviews correctness and suggests improvements. Give one concrete next check at a time. Start with a mental model and ask the learner to predict what will happen. For this stage give no code unless explicitly requested. When reviewing their work, identify the first broken assumption, explain the consequence and propose a way to verify the fix. Avoid writing a whole solution, cloning the authors' implementation or silently filling in missing modules.

## Method to preserve

Use SuperMimic v3 Fig. 2, Eqs. 1–3 and Algorithm A.1. Tracking clips provide goals. They do not contain executed simulator controls. One iteration has three phases.

1. Collect physics transitions with the current policy. Record executed actions, including any noise. Preserve episode boundaries, goal time, history and context.
2. Fit shared deterministic dynamics on consecutive logged actions starting at one recorded state. Feed predictions back for k = 8 steps.
3. Start from replay, generate fresh policy actions in the frozen world model for H = 32 steps, and differentiate survival-weighted return plus a terminal critic value through the model. Retain input gradients. Fit the critic separately on fixed imagined lambda-return targets. MuJoCo provides data and evaluation, outside this gradient path.

Begin with a single CPU simulation and a G1 walking clip. Later verify improvement in physics across multiple clips. Defer GPU throughput tuning, full datasets, velocity interfaces and deployment. Record changes to noise, resets, gains and network size as experimental deviations. No environment, replay, model or training code has been written at handoff. Never report setup or reference playback as learned control.

## Active assignment

Read CollectData.md before Environment.md. The learner understands the three phases and needs first-project implementation guidance. Start at 1.1 load_clip. Teach one function at a time in Chinese. Explain its file, purpose, example input, type, shape, output, useful API parameters and one observable check. Wait for the learner before introducing another function. Keep future assignments in the document. Do not assume Colab has the local files or share credentials, data or checkpoints through Git.
