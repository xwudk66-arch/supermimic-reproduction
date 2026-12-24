# SuperMimic · G1 核心算法复现

## B0 本地运行

在本仓库根目录使用 PowerShell。VS Code 选择下方的 Python。直接使用官方虚拟环境，避免同名包冲突。

~~~powershell
$py = '..\supermimic\.venv\Scripts\python.exe'
& $py infrastructure/b0.py
~~~

第一次运行需要编译 Warp 内核。脚本调用 mjlab 的 MotionLoader，30 Hz CSV 转为 50 Hz 的 data/walk.npz，跳过上传和视频录制。训练配置下两个并行 G1 各执行 64 步小幅随机动作，检查状态变化、有限值和连续窗口，结果保存在 data/b0.pt。每次运行覆盖这两个生成文件。没有使用训练好的策略。

## 从零安装

在本项目的父目录执行，三个仓库平级。需要 Git 和 uv。

~~~powershell
git clone https://github.com/HybridRobotics/supermimic.git
git -C supermimic checkout d6544542d7fccca325658216f9fc786d1cb52931
git clone https://github.com/HybridRobotics/mjlab_research.git
git -C mjlab_research checkout 379c55e88b1dec73f93943e524a879b2ebbf45c5
cd supermimic
uv sync --frozen --no-dev
uv pip install pytest==9.2.0
cd ../supermimic-reproduction
New-Item -ItemType Directory -Force data/lafan1/g1
Invoke-WebRequest 'https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/walk1_subject1.csv' -OutFile data/lafan1/g1/walk1_subject1.csv
~~~

原 CSV 的 SHA256 为 68C7887438E94F1F3D9EBACD3A8CE59251A22C7B05129A0F5D7CACAEDC48C28D。随后运行 B0。数据只在本地保留。

## 官方接口速查

从项目根目录导入 from infrastructure.b0 import make_env。先运行一次 B0 生成 NPZ。

~~~python
import torch
from infrastructure.b0 import make_env
env = make_env(num_envs=2, device="cpu")
try:
    obs, info = env.reset()
    print(obs.keys(), obs["full_state"].shape)
    action = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    next_obs, reward, done, extras = env.step(action)
    print(reward, done, extras["time_outs"])
finally:
    env.close()
~~~

- make_env 使用 mjlab.tasks 和 supermimic.tasks 注册任务。load_env_cfg 取出 SuperMimic-GenCoord-G1 的训练配置。设置并行数和本地 motion_file 后创建 ManagerBasedRlEnv，再用 RslRlVecEnvWrapper 包装。见官方 scripts/play.py 和 scripts/train.py。
- reset 重置所有环境，返回 TensorDict 和附加信息。step 接收归一化动作 [E,29]，推进 0.02 秒，返回新观测、[E] 奖励、[E] long 结束标记和字典。底层五项接口与包装器四项接口不同。包装器见 mjlab/rl/vecenv_wrapper.py。
- 结束行自动重置。done.bool() 包含两种结束，extras["time_outs"] 标记截断。下一行可能已经是新 episode 的起点。不要因一行结束而手动重置整批。
- env.unwrapped 是底层环境。command_manager.get_term("motion").time_steps、action_manager.action 都会随 step 改变。提前 clone。SimContext.from_env(base) 只建立一次，ctx.read(base) 读当前归一化物理参数。见官方 sim_context.py 和 runners/supermimic_runner.py 的 _step_and_store。

## B1

从 [Replay Buffer 作业](assignments/B1.md) 开始，在 replay_buffer.py 实现接口。tests/test_b1.py 提供分步测试。
