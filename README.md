# OpenPI for AgileX Piper

这是针对 AgileX Piper 六轴机械臂、Pika 串口夹爪和双 RealSense 相机改造的 π0.5 训练与部署项目。它不是通用 OpenPI 使用手册；数据、训练配置和部署脚本均以本项目为准。

当前任务提示词为：`pick up the red block and place it on the green block`。

## 目录与改动

| 路径 | 用途 |
| --- | --- |
| `examples/agilex/convert_agilex_data_to_lerobot.py` | 将同步后的原始 Piper episode 转为 LeRobot 数据集。 |
| `src/openpi/policies/piper_policy.py` | 双相机/8 维状态与动作的输入输出映射。 |
| `src/openpi/training/config.py` | `pi05_agilex_piper`（LoRA）和 `pi05_agilex_piper_full`（全参）训练配置。 |
| `src/openpi/training/data_loader.py` | 支持从 `local_files_dir` 直接读取本地 LeRobot 数据集。 |
| `Piper_control/` | 上位机运行脚本和安全复位脚本。 |

服务器约定路径：

```text
/groups/2/fdy/OpenPi/
├── agilex/data/                         # 原始采集 episode0, episode1, ...
├── eval_with_instruction_extracted/eval/ # 留出的离线评估 episode
└── openpi/                               # 本仓库
```

## 环境

训练和服务端使用仓库内 `.venv`（Python 3.11）；上位机使用独立的 `pi05-client` conda 环境。首次创建训练环境：

```bash
cd /groups/2/fdy/OpenPi/openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

以下服务端命令均假定当前目录为 `/groups/2/fdy/OpenPi/openpi`，并显式使用 `.venv/bin/python`。

## 1. 数据处理

原始每个 `episode*` 必须已经由采集同步工具写出各流的 `sync.txt`。转换器读取：

- 第三视角：`camera/color/thirdPersonCamera`
- 腕部视角：`camera/color/pikaGripperDepthCamera`
- 关节反馈：`arm/jointState/armJointState`
- 夹爪开口：`gripper/encoder/pikaGripper`
- 语言指令：`instructions.json` 中的 `full-instructions`（没有则使用默认任务提示）

转换结果为 30 FPS、双 RGB 图像、8 维 state/action 的 LeRobot 数据集。动作取下一帧的绝对目标；训练时前 7 维转换为 delta，最后一维夹爪开口保持绝对值。

```bash
.venv/bin/python examples/agilex/convert_agilex_data_to_lerobot.py \
  --dataset-dir /groups/2/fdy/OpenPi/agilex/data \
  --repo-id zty_group/agilex_piper_two_cameras \
  --fps 30 \
  --overwrite
```

输出位置固定为：

```text
/home/zty_group/.cache/huggingface/lerobot/zty_group/agilex_piper_two_cameras
```

`--overwrite` 会删除该输出数据集后重建；只在确认要完全替换转换结果时使用。若要同时写入鱼眼相机，增加 `--include-fisheye`，但当前 Piper 训练配置只使用前述两路相机。

## 2. 归一化统计与训练

每次数据集变化后，先重新计算归一化统计：

```bash
.venv/bin/python scripts/compute_norm_stats.py \
  --config-name pi05_agilex_piper
```

默认使用 LoRA 配置训练。当前配置使用 π0.5 base 权重、action horizon 10、batch size 32、30,000 步；已有实验名为 `stack_cube`。

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  .venv/bin/python scripts/train.py pi05_agilex_piper \
  --exp-name=stack_cube
```

检查点会保存至：

```text
checkpoints/pi05_agilex_piper/stack_cube/<step>/
```

已有 `5000`、`10000`、`15000`、`20000`、`25000`、`29999` 步检查点。要从头覆盖同名实验才加 `--overwrite`。`pi05_agilex_piper_full` 是全参微调备选配置，当前数据量较小时优先使用 LoRA。

## 3. 启动策略服务

选择一个完整检查点目录启动 WebSocket 服务（默认端口 `8000`）：

```bash
.venv/bin/python scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_agilex_piper \
  --policy.dir=checkpoints/pi05_agilex_piper/stack_cube/29999 \
  --port=8000
```

上位机默认连接 `10.105.0.3:8000`。开始真实运动前，先在服务端确认模型已加载完成，并确保端口可从上位机访问。

## 4. 上位机部署推理

将 `Piper_control/` 复制到上位机的 `~/pi05_deploy/`，并在 `pi05-client` 环境中运行。当前硬件序列号：

```text
第三视角 RealSense: 335122270819
腕部 RealSense:     260322278293
Pika 串口:           /dev/ttyUSB0
Piper CAN:           can0
```

先检查相机和预览，不会使能机械臂：

```bash
cd ~/pi05_deploy
conda activate pi05-client

python pi05_piper_sdk_runner.py --list-cameras

python pi05_piper_sdk_runner.py \
  --third-serial 335122270819 \
  --wrist-serial 260322278293 \
  --camera-fps 30 \
  --camera-timeout-ms 30000 \
  --camera-warmup-frames 1 \
  --preview --preview-seconds 20
```

不带 `--enable-motion` 时，runner 只采集一组观测并向策略服务请求一次动作，不发送使能或运动命令：

```bash
python pi05_piper_sdk_runner.py \
  --pika-port /dev/ttyUSB0 \
  --third-serial 335122270819 \
  --wrist-serial 260322278293 \
  --camera-fps 30 \
  --camera-timeout-ms 30000 \
  --camera-warmup-frames 1
```

确认环境安全、已停止其他 Piper/Pika 控制源后，才允许真实运动。`--chunk-steps 3` 表示每次策略返回 10 步动作时仅执行前三步；runner 还会限制单次关节和夹爪步长。

```bash
python pi05_piper_sdk_runner.py \
  --pika-port /dev/ttyUSB0 \
  --third-serial 335122270819 \
  --wrist-serial 260322278293 \
  --camera-fps 30 \
  --camera-timeout-ms 30000 \
  --camera-warmup-frames 1 \
  --chunk-steps 3 \
  --enable-motion
```

### 恢复初始状态

发生异常、手动停止或准备下一次推理前，清空机械臂运动路径，执行：

```bash
cd ~/pi05_deploy
conda activate pi05-client
python restore_start_joints.py
```

脚本会显示当前/目标关节角度并要求输入精确的 `MOVE`；确认后复位到记录的起始关节姿态，并将 Pika 夹爪打开到 `90 mm`。不要使用 `--yes` 绕过人工确认，除非机械臂周围已完全隔离且你明确需要自动化。

## 排障要点

- RealSense 超时：检查两相机都为 USB 3.x（`lsusb -t`），避免共用 USB 2.0 Hub，并先用 `--preview` 单独验证。
- `Piper joints could not be enabled`：检查 `can0`、机械臂上电和是否有其他控制程序占用；重新上电后可重试。
- Pika 不动作：确认 `/dev/ttyUSB0`、无其他串口控制源；复位脚本使用官方稳定范围上限 `90 mm`。
- 动作方向不对：先运行复位脚本，再检查第三/腕部相机序列号没有对调，并确认服务端使用的是 `pi05_agilex_piper` 配置与目标检查点。

## 离线评估数据

留出的三段带指令 episode 位于：

```text
/groups/2/fdy/OpenPi/eval_with_instruction_extracted/eval
```

它们不参与当前训练数据转换。离线预测误差可用于比较检查点，但不能替代真实闭环机械臂测试。
