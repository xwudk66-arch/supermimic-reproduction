"""Local motion conversion and official GenCoord physics smoke test."""

from pathlib import Path
import torch
import numpy as np
import mjlab.tasks
import supermimic.tasks
from mjlab.scripts.csv_to_npz import MotionLoader
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from supermimic.sim_context import SimContext

DATA = Path(__file__).resolve().parents[1] / "data"
TASK = "SuperMimic-GenCoord-G1"


def convert():
    # Joint order of mjlab.scripts.csv_to_npz.main for LAFAN1 G1.
    legs = "hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll".split()
    arms = "shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw".split()

    def pair(parts):
        return [f"{side}_{name}_joint" for side in ("left", "right") for name in parts]

    names = (
        pair(legs)
        + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
        + pair(arms)
    )
    m = MotionLoader(str(DATA / "lafan1/g1/walk1_subject1.csv"), names, 30, 50, "cpu")
    np.savez(
        DATA / "walk.npz",
        fps=[50],
        joint_names=names,
        joint_pos=m.motion_dof_poss.numpy(),
        joint_vel=m.motion_dof_vels.numpy(),
        root_pos_w=m.motion_base_poss.numpy(),
        root_quat_w=m.motion_base_rots.numpy(),
        root_lin_vel_w=m.motion_base_lin_vels.numpy(),
        root_ang_vel_w=m.motion_base_ang_vels.numpy(),
    )


def make_env(num_envs=2, device="cpu"):
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = num_envs
    cfg.commands["motion"].motion_file = str(DATA / "walk.npz")
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))


@torch.no_grad()
def smoke():
    torch.manual_seed(42)
    convert()
    env = make_env()
    try:
        base = env.unwrapped
        ctx = SimContext.from_env(base)
        motion = base.command_manager.get_term("motion")
        obs, _ = env.reset()
        print(obs)
        rows = []
        for i in range(64):
            a = 0.05 * torch.randn(env.num_envs, env.num_actions, device=env.device)
            row = dict(
                state=obs["full_state"].clone(),
                action=a.clone(),
                prev_action=base.action_manager.action.clone(),
                motion_time=motion.time_steps.clone(),
                sim_ctx=ctx.read(base).clone(),
                actor_obs=obs["actor"].clone(),
            )
            obs, reward, done, extras = env.step(a)
            truncated = extras["time_outs"].bool().clone()
            row.update(terminated=done.bool() & ~truncated, truncated=truncated)
            assert torch.isfinite(reward).all()
            rows.append(row)
        batch = {k: torch.stack([r[k] for r in rows], dim=1).cpu() for k in rows[0]}
        for k, v in batch.items():
            print(k, v.shape, v.dtype)
            assert torch.isfinite(v).all()
        done = batch["terminated"] | batch["truncated"]
        assert (~done.unfold(1, 7, 1)[:, :-1].any(-1)).any()
        assert batch["state"].diff(dim=1).abs().max() > 0
        print("Resets", done.sum(), "dt", base.step_dt)
        torch.save(batch, DATA / "b0.pt")
    finally:
        env.close()


if __name__ == "__main__":
    smoke()
