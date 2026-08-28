# Robot Policy Runtime

这是一个面向真实机器人运行的精简代码库，包含：

- Piper CAN 状态读取与安全限幅动作下发；
- 一台 RealSense 彩色相机采集；
- 可选 Xense 左右触觉采集；
- 可插拔的 OpenPI websocket / SmolVLA 推理；
- 7维和10维 EEF-6D 状态/动作协议；
- HDF5 到 LeRobot v2.1 转换；
- 模型接口 smoke test，不执行机械臂动作。

模型权重、数据、日志、视频和虚拟环境均不提交到 Git。

## 目录

```text
robot_policy_runtime/
├── README.md
├── LICENSE
├── requirements.txt
├── requirements-inference.txt
├── requirements-smolvla.txt
├── requirements-tactile.txt
├── requirements-lerobot.txt
├── scripts/
│   ├── setup_can.sh
│   ├── check_hardware.py
│   ├── collect.py
│   ├── test_model.py
│   ├── infer.py
│   ├── run_policy.py
│   └── convert_to_lerobot.py
└── src/robot_runtime/
    ├── camera.py
    ├── robot.py
    ├── tactile.py
    ├── executor.py
    ├── dataset.py
    └── policy.py
```

## 环境安装

```bash
cd robot_policy_runtime
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -r requirements-inference.txt
```

需要触觉时：

```bash
uv pip install --python .venv/bin/python -r requirements-tactile.txt
```

需要 LeRobot 转换时：

```bash
uv pip install --python .venv/bin/python -r requirements-lerobot.txt
```

`openpi-client` 通常从 OpenPI 源码安装：

```bash
uv pip install --python .venv/bin/python \
  -e /path/to/openpi/packages/openpi-client
```

SmolVLA 是可选的重依赖，只应安装在实际推理环境中：

```bash
uv pip install --python .venv/bin/python -r requirements-smolvla.txt
```

该文件使用与本仓库 LeRobot 转换器相同的固定 revision，避免训练、转换和推理 API
漂移。不要把未知版本的 LeRobot 与已有机器人运行环境混装。

## 硬件检查

```bash
sudo apt update
sudo apt install -y iproute2 can-utils
bash scripts/setup_can.sh can0 1000000
python scripts/check_hardware.py --can can0
```

检查脚本只读取 Piper 状态和一帧相机图像，不发送动作、不保存文件。

Xense 默认序列号：

```text
left  = OG001219
right = OG001218
```

使用触觉前请关闭 XenseGUI，并确认两个 `/dev/video*` 节点没有被其他进程占用。

## 采集数据

```bash
python scripts/collect.py \
  --dataset-dir data \
  --task-name demo \
  --duration 10 \
  --fps 30 \
  --can can0 \
  --wait-enter
```

加入触觉：

```bash
python scripts/collect.py \
  --dataset-dir data \
  --task-name demo \
  --duration 10 \
  --fps 30 \
  --can can0 \
  --tactile \
  --left-tactile-sensor-id OG001219 \
  --right-tactile-sensor-id OG001218 \
  --wait-enter
```

数据字段：

```text
observations/images/cam_left_wrist   # (T,H,W,3), RGB
observations/qpos                    # (T,7), 关节弧度 + 夹爪米
observations/eef_pose                # (T,7), XYZ米 + RPY弧度 + 夹爪米
observations/tactile/left/force      # (T,35,20,3), Fx/Fy/Fz
observations/tactile/right/force     # (T,35,20,3), Fx/Fy/Fz
action                              # 下一帧 qpos
```

不加 `--tactile` 就不会创建触觉字段。

## 模型接口测试

`test_model.py` 默认使用合成图像和合法的零运动状态，不需要相机或机械臂，适合先确认
policy backend、图像尺寸、状态维度和动作输出。默认 backend 仍为 OpenPI：

```bash
python scripts/test_model.py \
  --host 127.0.0.1 \
  --port 19147 \
  --state-mode eef6d \
  --expected-action-dim 10
```

SmolVLA checkpoint 的无硬件 smoke test：

```bash
python scripts/test_model.py \
  --policy-backend smolvla \
  --model-path /path/to/checkpoint \
  --device cuda \
  --state-mode joint7 \
  --expected-action-dim 7
```

SmolVLA 的 state/action 语义由训练数据决定，不能从模型名称推断。`state-mode`、action
维度和后续执行时的 `--action-mode` 必须与 checkpoint 的训练 representation 一致；
checkpoint 自带的 normalization/preprocessor/postprocessor 会在 adapter 内使用。

测试触觉字段传输：

```bash
python scripts/test_model.py \
  --host 127.0.0.1 \
  --port 19147 \
  --state-mode eef6d \
  --expected-action-dim 10 \
  --tactile
```

使用真实硬件读取、但仍然不发送动作：

```bash
python scripts/test_model.py \
  --host 127.0.0.1 \
  --port 19147 \
  --state-mode eef6d \
  --expected-action-dim 10 \
  --live
```

7维模型使用 `--state-mode joint7` 或 `--state-mode eef7`，并把期望动作宽度设为
`--expected-action-dim 7`。

## 推理输入

默认直接使用相机采集的原始分辨率，不做 `224x224` resize，也不创建占位图：

```text
observation.images.cam_left_wrist   # HWC 转 CHW，空间尺寸不变
observation.state
prompt
```

7维状态预测：

```bash
python scripts/infer.py \
  --can can0 \
  --frames 1 \
  --predict \
  --host 127.0.0.1 \
  --port 8000 \
  --state-mode joint7
```

当前 EEF-6D 模型：

```bash
python scripts/infer.py \
  --can can0 \
  --frames 1 \
  --predict \
  --host 127.0.0.1 \
  --port 19147 \
  --state-mode eef6d
```

加入触觉后，推理输入为：

```text
observation.tactile.force_grid_dual   # (2,35,20)
```

默认使用左右力向量模长；如果模型训练时使用了缩放，传入相同的 `--tactile-scale`。

## 推理并执行动作

`infer.py` 和 `test_model.py` 永远不会发送机器人动作。真实执行使用
`run_policy.py`，默认仍是 dry-run：

```bash
python scripts/run_policy.py \
  --host 127.0.0.1 --port 19147 \
  --action-mode eef6d_abs \
  --max-steps 1 --action-chunk-steps 1
```

默认 `--policy-backend openpi`，所以已有命令无需修改。SmolVLA 使用同一个 action-chunk
执行边界：

```bash
python scripts/run_policy.py \
  --policy-backend smolvla \
  --model-path /path/to/checkpoint \
  --device cuda \
  --action-mode joint_abs \
  --max-steps 1 --action-chunk-steps 1
```

当前 runtime 只有一台 RGB 相机，SmolVLA checkpoint 必须具有可唯一映射的单相机输入。
标准 SmolVLA adapter 不接受独立 Xense tactile feature；与 checkpoint 不兼容时会在机器人
资源初始化或动作执行前失败，而不是静默复制相机、丢弃触觉或猜测 representation。

确认 dry-run 输出正确后，才显式开启真实执行：

```bash
python scripts/run_policy.py \
  --host 127.0.0.1 --port 19147 \
  --action-mode eef6d_abs \
  --max-steps 1 --action-chunk-steps 1 \
  --speed-percent 10 \
  --execute-robot --confirm-execution
```

动作执行包含关节、平移、旋转、夹爪限幅。首次执行应清空工作区并保持物理急停可触达；
交互终端按 `q` 或 Escape 会请求 SDK 急停。

支持的动作模式：

```text
joint_abs
joint_delta
joint_delta_gripper_abs
eef_abs
eef_delta
eef_delta_gripper_abs
eef6d_abs
eef6d_delta
eef6d_delta_gripper_abs
```

## 转换为 LeRobot

```bash
python scripts/convert_to_lerobot.py \
  --input-dir data \
  --task-name demo \
  --output-dir converted \
  --repo-id robot_dataset \
  --variants joint_abs
```

7维 EEF：

```bash
python scripts/convert_to_lerobot.py \
  --input-dir data --task-name demo \
  --repo-id robot_dataset_eef \
  --variants eef_abs
```

10维 EEF-6D 和触觉：

```bash
python scripts/convert_to_lerobot.py \
  --input-dir data --task-name demo \
  --repo-id robot_dataset_eef6d \
  --variants eef6d_abs --include-tactile
```

转换器会丢弃每个 episode 最后一帧，因为动作定义为下一帧目标。目标目录已存在时，
需要显式传 `--overwrite`。

## Git

本目录是独立 Git 仓库，不依赖上一级工程：

```bash
cd /home/yunfei/robot_policy_runtime
git add .
git commit -m "Update robot policy runtime"
git branch -M main
git remote add origin <你的仓库地址>
git push -u origin main
```
