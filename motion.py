import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.transform import Rotation, Slerp

def load_clip(path) -> np.ndarray:
    df = pd.read_csv(path, header=None)
    output = df.to_numpy(dtype = float)
    return output #Have a shape of (T, 36), in which T stands for the time



def validate_clip(clip:np.ndarray) ->None: #Check whether the clip is valide or not
    checker = True
    shape = clip.shape
    size = len(shape)
    if size!= 2:
        checker = False
    elif shape[0] < 1:
        checker = False
    elif shape[1] != 36:
        checker = False
    
    else:
        mask1 = np.isfinite(clip)
        mask2 = np.isnan(clip)
        check_point_1 = mask1.mean()
        check_point_2 = mask2.sum()
        if check_point_1 != 1 or check_point_2 !=0:
            checker = False
        else:
            norm = np.linalg.norm(clip[:, 3:7], axis = 1)
            checker = np.allclose(norm, 1)

    if checker:
        return
    else:
        raise ValueError("The clip is not valide, check again!")



def get_frame(clip:np.ndarray, frame_idx:int) -> np.ndarray: #Get the picture we want
    if frame_idx < 0 or frame_idx > clip.shape[0] - 1:
        raise IndexError("Not a valid frame_idx")
    else:
        return clip[frame_idx].copy()



def split_frame(frame:np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(np.split(frame, [3, 7]))



def list_clips(dir: Path) -> list[Path]:
    output = list(dir.glob("*.csv"))
    if output:
        return sorted(output)
    else:
        raise ValueError("No csv file found, check your directory again")



def sample_clip(paths: list[Path], rng: np.random.Generator) -> Path:
    idx = rng.integers(len(paths))
    return paths[idx]


def sample_start_time(clip: np.ndarray, rng: np.random.Generator, fps: float = 30.0, margin: float = 0.22) -> float:
    t_max = (clip.shape[0] - 1)/fps
    high = t_max - margin
    if high<0:
        raise ValueError("Invalid input margin, check again")
    else:
        output = rng.uniform(low=0.0, high=high, size=None)
        return output



def to_qpos(frame: np.ndarray) -> np.ndarray:
    splits = split_frame(frame)
    new_quo = np.roll(splits[1], shift=1)
    return np.concatenate((splits[0], new_quo, splits[2]))



def get_pose_at_time(clip: np.ndarray, time: float, fps: float = 30.0) -> np.ndarray:
    """Interpolate a reference pose in seconds and return MuJoCo qpos."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not 0 <= time <= (clip.shape[0] - 1) / fps:
        raise ValueError("Time is outside the motion clip")

    u = time * fps
    i = int(u)
    alpha = u - i
    frame1 = get_frame(clip, i)
    if alpha == 0 or i == clip.shape[0] - 1:
        return to_qpos(frame1)

    frame2 = get_frame(clip, i + 1)
    splits1 = split_frame(frame1)
    splits2 = split_frame(frame2)
    r_p = (1 - alpha) * splits1[0] + alpha * splits2[0]
    j_p = (1 - alpha) * splits1[2] + alpha * splits2[2]

    # Keep XYZW for SciPy. Only to_qpos converts it to MuJoCo's WXYZ.
    rotations = Rotation.from_quat(np.stack((splits1[1], splits2[1])))
    interpolator = Slerp([0.0, 1.0], rotations)
    q_p = interpolator(alpha).as_quat()
    return to_qpos(np.concatenate((r_p, q_p, j_p)))


def get_goal(clip: np.ndarray, time: float, fps: float = 30.0, control_dt: float = 0.02, horizon: int =10)-> np.ndarray:
    output = []
    if time+horizon*control_dt > (clip.shape[0]-1)/fps:
        raise ValueError("In valid time")
    for i in range(1, horizon+1):
        output.append(get_pose_at_time(clip, time + i*control_dt, fps))
    return np.stack(output, axis=0)

    



