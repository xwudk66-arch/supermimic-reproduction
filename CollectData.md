# Collect Data 自学作业

**今天只做 1.1。** 每次写一个函数，先用真实输入检查返回值，再往下走。下文文件名都是建议，仓库没有预写答案。之前的 Environment.md 留作查阅。

## Assignment 1 · 把一条参考动作读进来

### 1.1 ｜ load_clip

**在哪里写**　项目根目录新建一个与 README.md 同级的 `motion.py`。以后它只处理参考动作。现在里面只需要一个函数。

**为什么写**　硬盘上的 CSV 是文本。接下来要能用行号取出机器人某一帧的姿态，所以把整张表读成数字数组。暂时不用随机采样、MuJoCo 或 Torch。

| 问题 | 约定 |
|---|---|
| 输入 | 一个 `pathlib.Path` 对象，表示一个 CSV 文件的位置。调用者传入路径，函数内不要写死文件名 |
| 测试文件 | 从仓库根目录运行时用 `data/lafan1/g1/walk1_subject1.csv` |
| 文件长什么样 | 第一行就是数据。每行 36 个十进制数字，用逗号隔开，没有时间戳或表头 |
| 返回 | 一个 `numpy.ndarray`，元素类型 `np.float64`，形状 `(T, 36)`。T 是文件实际帧数 |
| 推荐工具 | `numpy.loadtxt`。查它的 `delimiter`（分隔符）、`dtype`（元素类型）、`ndmin`（最少维数）参数。不要跳过第一行 |
| 验收 | 样例形状为 `(7840, 36)`。第 0 行形状为 `(36,)`。第 0 行第 2 列约为 `0.796553` 米，这是骨盆高度。用 `np.isclose` 比较 |
| 常见问题 | 返回 None 通常是只打印了结果。少一行先看有没有跳过表头。找不到文件先看 `Path.cwd()` |

**停在这里。** 能说清文件路径、整段动作和一帧姿态各是什么，就可以交给 Gemini 或 Codex 看了。

### 1.2–1.4 ｜ 读懂每列

下面每一行都是一个独立任务。记号 F[36] 表示形状为 (36,) 的 NumPy float64 数组，F[T,36] 同理。切片右端不包含在内。

| 编号与函数 | 用途与输入 | 返回 | 推荐工具与验收 |
|---|---|---|---|
| 1.2 validate_clip | 检查 frames F[T,36] | 合法返回 None，否则抛 ValueError | ndim、shape、np.isfinite、np.linalg.norm。拒绝空表、35 列、NaN 和明显非单位四元数。长度容差先用 1e-4 |
| 1.3 get_frame | frames 与帧号 i（int） | 独立的 F[36] | 索引、copy。只接受 0 ≤ i < T，修改返回值不改变原表 |
| 1.4 split_frame | 一行 F[36] | 三个数组，位置 F[3] 米、四元数 F[4] XYZW、关节角 F[29] 弧度 | 切片 0:3、3:7、7:36。第 0 帧第一个关节约 −0.119781 |

## Assignment 2 · 选择片段和时间

文件仍是 `motion.py`。一次 episode 重置时选一条 clip 和起点，后续每个控制步沿着同一条时间轴前进。先用固定起点 0 秒，再加入随机性。下列均匀采样是教学简化，论文附录 D.1 还会优先抽取低回报片段。

| 编号与函数 | 用途与输入 | 返回 | 推荐工具与验收 |
|---|---|---|---|
| 2.1 list_clips | 目录 Path | list[Path] | Path.glob、sorted。只列 CSV，空目录报错，本机当前有一条 |
| 2.2 choose_clip | 路径列表与 np.random.Generator | 一个 Path | rng.integers。仅一条时总返回它，选完调用 1.1 |
| 2.3 choose_start | T（int）、源帧率 fps（float）、随机数生成器 | 起点秒数 float | rng.uniform。最后时刻为 (T−1)/fps，预留 0.22 秒供本步及下一步的未来目标，过短报错 |
| 2.4 to_qpos | CSV 一帧 F[36] | MuJoCo 顺序 F[36] | np.concatenate。XYZ 不动，XYZW 改 WXYZ，保留核对过的关节顺序。首帧输出下标 3 约 0.999709 |
| 2.5 pose_at | frames、时间秒 float、fps=30 | 插值后的 MuJoCo 姿态 F[36] | floor、线性插值、旋转用球面插值 Slerp（可选 SciPy，默认 XYZW）。先插值再转换顺序。0.02 秒位于源第 0 和 1 帧之间的 60%，检查四元数单位长度和末帧边界 |
| 2.6 goal_at | frames、当前参考时间 t（秒） | 未来目标 F[10,36] | np.stack 和 2.5。取 t+0.02 到 t+0.20 秒。越界时结束片段，别拼到下一条 |

这里用 10 个未来完整姿态作为教学输入。论文确认了未来 10 帧，具体特征编码还需核对。每一步用起点加控制步号乘 0.02 算时间。

## Assignment 3 · 让仿真器从一个已知状态出发

新文件 `sim.py` 只管物理。M 表示 mujoco.MjModel，D 表示 mujoco.MjData。State 暂用含 qpos F[36]、qvel F[35]、time float 的字典，适合检查本场景的状态变化。它不是通用的完整仿真快照。

| 编号与函数 | 用途与输入 | 返回 | 推荐工具与验收 |
|---|---|---|---|
| 3.1 load_scene | assets/unitree_g1/scene.xml 的 Path | M 和 D | MjModel.from_xml_path、MjData。检查 nq=36、nv=35、nu=29，逐项核对关节与执行器名 |
| 3.2 reference_velocity | M、相邻两个参考姿态 F[36]、间隔秒 float | F[35] | mj_differentiatePos。相同姿态给零速度，不能直接相减四元数 |
| 3.3 reset_sim | M、D、起始姿态和速度 | 原地更新 D，返回 None | mj_resetData、写入 qpos 和 qvel、mj_forward。先用默认姿态和零速度，再接 2.5 和 3.2。仿真时间归零，参考起点单独记录 |
| 3.4 snapshot | D | State | copy、float。后续改变 D 后旧快照不变 |
| 3.5 advance | M、D、目标关节角 F[29] | 原地更新 D，返回新 State | 写 ctrl、mj_step、mj_forward、3.4。先用当前关节角做目标。检查 0.02 秒是物理步长的整数倍。本机 10 步，论文 4 步。刷新派生量后再读身体位置 |

先让 3.4 → 3.5 产生一对状态。这就是旧 Task 1 中的物理实验，单独检查时间和数据复制。

## Assignment 4 · 从机器人观测得到控制输入

新文件 `control.py`。前面用 NumPy，只有策略边界需要 Torch。先固定环境参数、关闭传感器噪声。下文动作是归一化量，关节目标是弧度，二者分开保存。

| 编号与函数 | 用途与输入 | 返回 | 推荐工具与验收 |
|---|---|---|---|
| 4.1 observe | M、D、默认关节角和上次实际动作各 F[29] | F[93] | np.concatenate，mj_objectVelocity 取骨盆局部角速度，xmat 转置把世界单位重力转到骨盆系。依次拼相对关节角 29、关节速度 29、角速度 3、重力方向 3、上次动作 29。直立时重力约 (0,0,−1) |
| 4.2 update_history | 旧历史 F[10,93] 或 None、新观测 F[93] | 新历史 F[10,93] | np.repeat、np.concatenate。首次重复首帧，之后移除最旧行。重置时清历史且上次动作置零 |
| 4.3 policy_inputs | 历史和 2.6 的目标 | 两个 torch.float32 Tensor，形状 (1,10,93) 和 (1,10,36) | torch.as_tensor、unsqueeze。1 表示一台机器人。只在接真实策略时做 |
| 4.4 act | 历史、目标、可选策略 | 干净动作 F[29] | 先用 np.zeros 做测试替身，不需要训练。接入策略后使用 4.3、torch.no_grad、squeeze(0)、cpu、numpy。检查形状和有限值 |
| 4.5 explore | 干净动作、标准差 float、随机数生成器 | 实际归一化动作 F[29] | rng.normal。先用 0 验证不变，再试论文表 A.5 的 0.1。不要覆盖干净动作 |
| 4.6 to_target | 实际动作、默认角度、缩放，均 F[29] | 目标角度 F[29] | 逐元素乘加。零动作映射到默认姿态，检查执行器范围并记录限幅。缩放、增益需另行核对，当前 XML 已有位置执行器 |

## Assignment 5 · 给一次交互打分并保存

`tracking.py` 管评价，`replay.py` 管存储。先在一条调试记录上验证字段，完整奖励单独补齐。参考姿态使用另一份 D，绝不能覆盖正在运动的机器人。

| 编号与函数 | 用途与输入 | 返回 | 推荐工具与验收 |
|---|---|---|---|
| 5.1 reference_data | M、独立参考 D、下一时刻目标姿态和速度 | 更新后的参考 D | 写入姿态速度、mj_forward。实机仿真 D 应保持不变 |
| 5.2 root_error | 仿真 D 和同一时刻的参考 D | 高度绝对差、倾斜误差两个 float | abs、xpos、xmat。倾斜误差是两个局部单位重力 z 分量之差的绝对值。相同姿态均为零 |
| 5.3 end_flags | 两个误差、下一步是否有完整目标 bool | terminated 与 truncated 两个 bool | 高度差 >0.25 米或倾斜误差 >0.8 表示失败。参考不足单列为截断。测阈值两侧 |
| 5.4 debug_reward | 高度差 float | float | np.exp，先用 exp(−(误差/0.3)²) 检查时间对齐，零误差得 1。只用于调试，不作为论文训练奖励 |
| 5.5 transition | 前后 State、实际动作、目标角、观测、目标、奖励、两个结束标记、episode 编号、步号、clip 路径、参考秒数、固定物理配置 ID | 一条 dict | copy.deepcopy。保存实际加噪动作，保留可重建的历史及参考索引。后续 step 或 reset 不得改变旧值 |
| 5.6 append_transition | 有容量的 deque 与一条记录 | 原地更新，返回 None | collections.deque(maxlen=...)、append。容量 2 放入 3 条只留最后两条 |

正式奖励按附录 A 表 A.2 恢复身体和根节点跟踪、动作平滑、关节限位与时间缩放。到那一步另拆作业。调试记录标记 reward 版本，不混入正式回放。

## Assignment 6 · 最后才把函数串起来

`collect.py` 负责调用其他文件。一次控制步得到一条记录，一次训练迭代可以采集多条。

| 编号与函数 | 用途与输入 | 返回 | 推荐工具与验收 |
|---|---|---|---|
| 6.1 begin_episode | M、D、文件列表、随机数生成器、episode 编号 | episode 字典，含 clip、frames、起点、步号 0、首帧历史、上次动作 | 2.2 → 1.1 → 1.2 → 2.3 → 2.5 → 3.2 → 3.3 → 4.1–2。先从 0 秒开始 |
| 6.2 collect_one | M、D、参考 D、episode、策略、随机数生成器、控制参数、回放队列 | 当前记录及更新后的 episode | 3.4 保存起点 → 2.6 取目标 → 4.4–6 产生控制 → 3.5 推进 → 5.1–4 对齐下一时刻打分 → 5.5–6 保存 → 更新历史与步号。只新增一条，终止状态入库后才重置 |
| 6.3 collect_n | 同上及步数 N（int） | N 条新增记录的计数和当前 episode | 重复 6.2，结束后调用 6.1。同一 episode 内前一条 next_state 等于后一条 state。未来训练世界模型时按 episode 和连续步号切 8 步窗口 |

**本作业终点**　能追踪一条记录中每个数字的来源。零动作替身只能验证数据流，不能证明学会走路。

依据为 SuperMimic v3 图 2、附录 A、D 和 [LAFAN1 G1 数据说明](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)。函数划分、数据结构、历史填充和调试方式均为学习建议。
