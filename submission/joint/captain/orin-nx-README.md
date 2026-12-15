# 火眼金睛 · Orin NX 场馆应用系统

东莞理工学院 悟空战队　2026-12-15

本目录是《火眼金睛》在 Orin NX 16GB 上运行的场馆应用系统：实时落点推理、单桌场馆服务、管理页与手机观看页、本地直播、比赛分析、模型权重、单元测试和板端实验证据。它与根目录的官方双任务评测工程 `participant/` 分开存放。

## 与评测镜像的关系

- 根目录 `participant/`、`Dockerfile`、`.dockerignore` 和 `captain.sh` 只用于构建和验收官方算法评测镜像。
- 本目录不参与 Docker 构建，也不要复制到 `/participant`。`.dockerignore` 只保留 `Dockerfile` 和 `participant/**`，`captain.sh` 也只校验和部署 `participant/`，因此本目录不会被带入评测镜像。
- 本目录的模型与根目录 `participant/pingpang/participant/weights/` 中的三份乒乓球模型同源；这里保留 Orin NX 在线系统直接使用的 ONNX 权重和 RTMO-S 拆分结果，便于单独审阅和部署。

## 目录结构

```text
orin-nx/
├── README.md                      本说明
├── eagle_eye/                     Orin NX 应用代码、测试与逐轮证据
│   ├── src/                       实时推理、在线出点、姿态、推流与分析旁路
│   ├── scripts/                   板端启动、评分、实验和模型拆分脚本
│   ├── service/                   V1.0 场馆服务、管理页、观看页、systemd 与安装脚本
│   ├── stream/                    独立推流实验说明
│   ├── camera/                    D435i 采集诊断
│   ├── tests/                     57 项单元测试
│   └── benchmarks/                板端结果、服务验收与逐轮实验记录
├── models/                        Orin NX 使用的 ONNX 源权重与校验和
│   └── pose-split/                RTMO-S 拆分后的卷积与解码 ONNX
├── submission/src/participant/pingpang/participant/
│                                   eagle_eye 导入的乒乓球算法模块（与仓库一致）
├── archive/preliminary/participant/pingpang/core/
│                                   单元测试使用的官方 core 类型
├── archive/preliminary/analysis/precision_plan/pingpang_training_split.json
├── experiments/nano_baseline/training_split.json
├── tools/pp_eval.py               板端在线评分脚本依赖的评测器
├── docs/defense/README.md         板端答辩记录
└── SHA256SUMS                     本目录逐文件校验清单
```

`eagle_eye` 内部的相对链接、测试路径和脚本路径按仓库原布局保留，因此复制到仓库外后仍可独立运行单元测试和评分脚本。

## 内容摘要

- **板端实时推理**：`eagle_eye/src/replay.py`、`online_landings.py`、`visual_review.py`、`adaptive_views.py`、`input_transform.py`、`jetson_ball_runtime.py`、`jetson_pose.py` 和 `analysis_tap.py`。第 30 轮冻结配置使用 `cached`、按需镜像复核、自动提亮与 RTMO-S TensorRT FP16 卷积加 CPU 解码。
- **场馆服务 V1.0**：`eagle_eye/service/server.py`、`sessions.py`、`analysis.py`、`power.py`、`static/`，支持管理员开场、续时、收场、每场二维码、WebRTC/HLS 观看、按帧号叠加落点、俯视图和比赛分析面板；无云端依赖，不保存整场视频。
- **模型**：`models/ball.onnx`、`models/table.onnx`、`models/rtmo-s.onnx`，以及由 `eagle_eye/scripts/split_pose.py` 生成的 `models/pose-split/{pose-conv.onnx,pose-decode.onnx,pose-split.json}`。校验和见 `models/SHA256SUMS` 与 `SHA256SUMS`。
- **测试与证据**：`eagle_eye/tests/` 共 57 项单元测试；`eagle_eye/benchmarks/` 保存板端逐轮结果、服务验收数据和实验说明，`docs/defense/README.md` 汇总第 26–30 轮答辩记录。

## 板端部署

详细步骤以 `eagle_eye/README.md`、`eagle_eye/service/README.md` 和 `eagle_eye/benchmarks/README.md` 为准。以下为交接时的要点。

### 1. 板端既有环境

目标设备为 Orin NX 16GB（Jetson Linux R35.6.4），需要 Python 3.8、JetPack 运行时、TensorRT 8.5、ONNX Runtime、OpenCV、D435i 相机、MediaMTX 1.22.1 和板端 Python 依赖。板端已有的 `~/board-tests/net-review-84dca69/` 提供 `benchmark.py`、官方框架、公开素材、权重和按目标机生成的 TensorRT 引擎；`~/china-mobile-pingpong/python_deps` 提供板端依赖；MediaMTX 可执行文件位于 `~/mediamtx-bin/mediamtx`。这些板端环境、Python 依赖、第三方二进制和目标机专用的 `.engine` 文件不作为本包重复携带。

### 2. 部署应用与服务

将本包的 `eagle_eye/src` 和 `eagle_eye/service` 放到板端 `~/eagle-eye-v1/eagle_eye/` 下，保留相对目录结构。核对 `eagle_eye/service/config.json` 中的 `worker_env` 路径（`EAGLE_BOARD_DIR`、`EAGLE_DEPS`、`POSE_DIR`、`CAMERA_INDEX`、`STREAM_THREAD_CPUS`）。随后按 `eagle_eye/service/README.md` 设置管理员密码、安装 `eagle-eye`、`eagle-media` 用户服务，并在空闲时按需安装 `eagle-power` 与风扇曲线：

```bash
cd ~/eagle-eye-v1/eagle_eye/service
python3 server.py --set-password
```

### 3. 模型与 TensorRT 引擎

- 将 `models/` 中的 `ball.onnx`、`table.onnx`、`rtmo-s.onnx` 部署到板端 benchmark 环境对应的 `participant/pingpang/participant/weights/` 目录，或与板端现有同哈希权重核对后保留。
- `models/pose-split/` 已包含 RTMO-S 的固定尺寸卷积与解码拆分结果；将其作为 `POSE_DIR`（例如板端原路径 `board-tests/net-review-84dca69/eagle-pose.oqiJzw8z`）的源文件，并在 Orin NX 上构建卷积引擎：

```bash
export POSE_DIR="$HOME/board-tests/net-review-84dca69/eagle-pose.oqiJzw8z"
/usr/src/tensorrt/bin/trtexec --onnx="$POSE_DIR/pose-conv.onnx" --workspace=1024 --fp16 \
    --buildOnly --saveEngine="$POSE_DIR/pose-conv.engine"
```

- 球检测 TensorRT 引擎（`ball-fp16.engine`、`ball-384x216-fp16.engine`、`ball-384x216-b2-fp16.engine`）与平台相关，需保留板端已有引擎或在 Orin NX 上由 `models/ball.onnx` 生成，本包不直接携带。
- `submission/src/participant/pingpang/participant/` 是 `eagle_eye` 导入的算法模块源码；部署到板端 `participant` 包目录并保证其在 `PYTHONPATH` 中（板端已有的 benchmark 环境会自动处理）。

### 4. 自检

在解压后的 `orin-nx` 目录执行：

```bash
sha256sum -c SHA256SUMS
python -m unittest discover -s eagle_eye/tests
```

第一条核对本目录全部文件；第二条在具备 NumPy/OpenCV 的 Python 环境中运行 57 项单元测试。板端真实相机、直播和功耗测试命令见 `eagle_eye/README.md` 与 `eagle_eye/service/README.md`。

## 边界说明

- 本目录是参赛应用系统代码与交付材料，不是官方评测入口；官方评测入口和双任务工程位于根目录 `participant/`。
- 公开验证视频、标注、历史预测、板端 TensorRT 引擎、板端 Python 依赖、MediaMTX 二进制和凭据不在本包内。
- `eagle_eye/benchmarks/` 中的公开集与自采数据均参与过开发；现场实打到手机显示的延迟、隐藏集成绩等仍需按交付核对文档在正式环境中验证。
