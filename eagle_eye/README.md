# 鹰眼 · Orin NX

[答辩摘要](../docs/defense/README.md) · [逐轮结果](benchmarks/README.md) · [相机诊断](camera/) · [直播推流](stream/README.md) · [本地服务](service/README.md) · [回放入口](src/replay.py)

算法冻结在第 30 轮 cached 配置，不再改模型与规则。现场剩余验证清单见[交接](../docs/HANDOFF.md)。

## 板端启动

保留 `src/` 和 `scripts/` 的相对位置。在板上已有的 benchmark 环境中，从仓库根目录运行以下命令。默认读取 `~/board-tests/net-review-84dca69` 下的 benchmark.py、官方框架、模型、引擎和素材，可通过 `EAGLE_BOARD_DIR` 指定其他目录。还需配置板端 Python 依赖。

```bash
bash eagle_eye/scripts/run_adaptive.sh online-public
INPUT_TRANSFORM=auto VISUAL_REVIEW=1 bash eagle_eye/scripts/run_adaptive.sh online-validation
```

默认使用原图。复现第 20 轮的时钟设置和 CPU 绑定见[实验记录](benchmarks/README.md)。旧板端平铺部署可把 [src](src/) 内全部 Python 文件与 [run_adaptive.sh](scripts/run_adaptive.sh) 放在同一目录。

## 本地检查

从仓库根目录执行 `python -m unittest discover -s eagle_eye/tests`。测试使用决赛源码与初赛归档中的官方 `core` 类型。保留两处目录。评分和分析脚本位于 [scripts](scripts/)，原始输出和评分结果位于 [benchmarks](benchmarks/)。

## 没有现场击球时怎样测整链负载

仅在压力测试中使用 `online-stress`。相机正常完成 1080p30 YUYV 取流和 BGR 解码，每次成功读帧后替换为预加载的 Nano 对打画面。每个输入都执行 RGB 转换、归一化、球检测、台面和运动判断、按需复核及在线日志写出。不会保存相机画面。相机出现时间戳缺口时，录像仍顺序推进一帧，因此准确率无法体现真实丢帧导致的轨迹断裂。

```bash
sudo -v
export INPUT_TRANSFORM=auto VISUAL_REVIEW=1 USB_IRQ_CPU=2 LOAD_STATS=1
ANGLE=0 FRAMES=900 READ_DEPTH=1 taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-stress continuity
ANGLE=0 FRAMES=900 READ_DEPTH=4 taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-stress burst
ANGLE=0 FRAMES=900 READ_DEPTH=4 RALLY_REPEATS=4 taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-stress burst
```

板端沿用 `benchmark.CLIPS` 的起始帧。45° 和 90° 测试用 `FRAMES=800`。预加载 900 帧需要约 5.21 GiB 内存，启动和预加载耗时单独排除，重复时复用这一块内存。重复片段接缝可能影响判断，多轮连续测试仅用于负载，不计精度。真实击球时使用 `online-camera`，指定 `CAMERA_SIZE=1080p`，此时模型直接处理相机帧。

将输出目录下的 `results` 拷回本机后，运行以下命令。采样使用板端单调时间对齐逐帧处理区间，排除首个不完整的 500 ms 周期。功耗为板端 VDD_IN 采样，CPU 为在线核心的算术平均。

```bash
python eagle_eye/scripts/summarize_load.py /path/to/results
python eagle_eye/scripts/score_online.py /path/to/single-pass/results --gt /path/to/gt.jsonl
```

## 姿态复核加速实验

默认使用 CPU 运行完整 RTMO-S。可选配置把固定尺寸的卷积部分交给 TensorRT FP16，在 CPU 上保留原模型的动态候选筛选、非极大值抑制和关键点解码。球检测、台面模型和姿态证据规则相同。需要与板端相同的原始 RTMO-S 权重。

在安装 ONNX 和 ONNX Runtime 的主机上运行拆分脚本。脚本检查单帧 FP32 拆分前后的输出，并记录原模型 SHA-256。将生成的两个 ONNX 文件和一份 JSON 一起放入板端的独立目录。

```bash
python eagle_eye/scripts/split_pose.py /path/to/rtmo-s.onnx ./pose-split
```

在目标板上构建对应版本的引擎。以下使用 TensorRT 8.5，`POSE_DIR` 使用绝对路径。取消该变量即可恢复 CPU 路径。测试需开启视觉复核。

```bash
export POSE_DIR="$HOME/pose-split"
/usr/src/tensorrt/bin/trtexec --onnx="$POSE_DIR/pose-conv.onnx" --workspace=1024 --fp16 \
    --buildOnly --saveEngine="$POSE_DIR/pose-conv.engine"
export INPUT_TRANSFORM=auto VISUAL_REVIEW=1 USB_IRQ_CPU=2
READ_DEPTH=1 taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-public cached
STRESS_VIDEO=v000028 READ_DEPTH=4 LOAD_STATS=1 taskset -c 1-7 \
    bash eagle_eye/scripts/run_adaptive.sh --maxn online-stress cached
python3 eagle_eye/scripts/check_pose_pairs.py "$HOME/board-tests/net-review-84dca69" "$POSE_DIR"
```

`STRESS_VIDEO` 可指定板端公开清单中的任一 1080p 视频，覆盖 Nano 片段选择、机位与帧数。源视频按相机成功读帧的节奏逐帧送入模型。25 FPS 的片段在 30 FPS 摄像头上播放约快 20%。按帧号对照预测，不能把这类测试当成现场比赛计时。

### 第 27–30 轮配置

在上述板端环境中，确认 `POSE_DIR` 指向已构建的引擎、解码器和拆分记录所在目录。以下命令均使用 D435i 真实采集，模型输入为录像。单遍跑 Nano 三机位时，0° 用 900 帧，45° 和 90° 各用 800 帧。连续压测复用同一块预加载内存，上限 6 GiB，且分配前要求扣除该缓冲后仍有 4 GiB 可用。

```bash
export INPUT_TRANSFORM=auto VISUAL_REVIEW=1 REFRESH_SURFACE=1 USB_IRQ_CPU=2
export READ_DEPTH=8 CAMERA_BUFFERS=6 LOAD_STATS=1
unset STRESS_VIDEO RALLY_REPEATS
ANGLE=0 FRAMES=900 taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-stress cached
ANGLE=0 FRAMES=900 RALLY_REPEATS=4 taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-stress cached
STRESS_VIDEO=v000028 RALLY_REPEATS=6 taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-stress cached
```

`REFRESH_SURFACE=1` 在遮挡后球重新出现且向上运动时按需补查不同帧的台面轮廓，需要同时开启 `VISUAL_REVIEW=1`。改用 `priority` 可复测限制额外推理的方案。它在公开集漏掉两个计分落点，现场候选仍使用 `cached`。默认启动参数保持原图、continuity 和 CPU 姿态后端。详见[逐轮结果](benchmarks/README.md)。
