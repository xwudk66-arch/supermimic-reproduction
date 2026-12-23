# Environment lab

## Local setup verified on Windows

Python 3.12, MuJoCo 4.2.0 and NumPy 2.5.5 are in the local .venv. The original [Menagerie G1 scene](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_g1) lives under assets/unitree_g1 with g1.xml, the referenced meshes and license. These files are local only. This is a learning model with position actuators and its own gains. Treat paper-equivalent gains, action scaling and collision settings as unresolved.

To reopen from the repository root in PowerShell, run this viewer command.

    .\.venv\Scripts\python.exe -m mujoco.viewer --mjcf=assets/unitree_g1/scene.xml

Use Space to pause or resume and Backspace to reset. Expand Control and inspect a single joint. Gravity is active when running. The viewer is optional for logging. See [Python bindings](https://mujoco.readthedocs.io/en/stable/python.html) and [Simulation](https://mujoco.readthedocs.io/en/stable/programming/simulation.html).

## Reference motion

[One walking clip](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/walk1_subject1.csv) is saved locally in data/lafan1/g1. The [source card](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) specifies 30 fps. Verified 7,840 numeric rows without a header, 36 columns each. Root XYZ, quaternion XYZW, then 29 joint angles. Reorder the quaternion to WXYZ before writing MuJoCo qpos. Verify joint names with any new asset. Use timestamps for 50 Hz playback, interpolate translation and joint angles and use sign-aware spherical interpolation for rotation. Derive velocities separately. Use a separate data instance for the reference skeleton.

For later full-scale work request access to [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), fetch g1.tar.gz and metadata after approval and inspect g1/csv/<date>/ files. Verify the release conventions separately. Paper Appendix E describes filtering. No BONES-SEED data has been fetched.

## Milestones for the learner

1. Inspect MjModel dimensions and MjData. The local scene gives qpos 36, qvel 35 and ctrl 29. The floating base has seven pose coordinates and six velocity components. Joint and actuator names match in order for this scene.
2. Design reset and one step with no neural network. Restore data, set initial conditions, refresh derived quantities with mj_forward and clear history. Copy the initial state. Hold one position target for 10 steps of 0.002 s. Verify 0.020 s elapsed. The paper uses 4 steps of 0.005 s (Fig. 5). Match the control interval and document this difference.
3. Copy the next state. Refresh derived quantities before reading post-step body poses. Record episode, control index, time, state, actual action, actuator target and next state. Preserve the terminal transition before reset. Verify continuity inside an episode and independence of saved snapshots from later mutations.
4. Add timed reference playback, then tracking rewards and failure checks (Appendix A). Track clip ID, reference time, context, clean observation, rewards, failure and truncation separately. Distinguish a replayable physical state from the actor's 93-feature observation. Check that 50 control decisions advance exactly one second within numerical tolerance.

The first three checks are learner exercises. Setup testing confirmed scene loading and the 20 ms interval using the stock engine. No custom environment exists yet.
