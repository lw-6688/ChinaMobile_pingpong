# 鹰眼 Orin NX 识别提速

沿用球、球台、姿态权重。球模型输入为 `384×216`，每帧都计算原图和水平镜像。三级流水线分别处理解码及颜色转换、球检测和 CPU 后处理，依原始帧序消费结果。球检测向前排一个帧任务，解码只预读下一帧。

## 板上回放

0°、45°、90° 各 240 帧，起始原片帧号分别为 4161、4473、4600。源文件为 Nano 实拍 1080p30。整链吞吐计入视频定位和片末落点复核，模型载入单独计时。

| 方案 | 整链 FPS | 帧处理循环 FPS | 相对 25W 基线的落点输出 |
| --- | ---: | ---: | --- |
| 25W 串行基线 | 9.98 | — | 18 个 |
| MAXN 三级流水线，姿态 2 线程 | 20.67 | 25.84 | 逐项一致 |
| MAXN 三级流水线，姿态 4 线程 | 22.54 | 25.85 | 逐项一致 |
| MAXN 三级流水线，姿态 6 线程 | **23.37** | **25.99** | 逐项一致 |
| MAXN 双路合批、三级流水线，姿态 2 线程 | 20.38 | 25.44 | 18 个帧号一致，最大坐标差 0.004 原图像素 |

采用 `three-stage --pose-threads 6` 作为本轮回放候选。45° 片段的片末复核从 MAXN 默认双线程的 3.20 秒降至 1.27 秒。短时 MAXN 测试采样期间 GPU 峰值温度约 62 °C，板入口功率样本最高约 19.3 W，测试后恢复 25W。测试衡量同一模型基线的一致性。实机另行核验了原生 720p30 采集，表中的识别结果均来自 1080p 回放。落点在片末确认，持续相机输入下的出点延迟还有待验证。

## 答辩引用

> 在 Jetson Orin NX 16GB 上，鹰眼保留原模型权重和逐帧双路球检测。通过提高 GPU 频率上限、并行执行解码、球检测和后处理，以及加快姿态复核，三个机位共 720 帧的离线回放整链吞吐由 9.98 FPS 提升到 23.37 FPS，约为原来的 2.34 倍。优化前后 18 个落点的帧号和坐标完全一致。

图表可直接引用下表。短片实验只调整功耗档，用于解释 GPU 频率的单独贡献。三机位实验用于报告整体吞吐和落点一致性。

| 对照 | 25W 基线 | MAXN 候选 | 样本 |
| --- | ---: | ---: | --- |
| 仅切换功耗档 | 10.23 FPS | 17.26 FPS | 同一段 90° 录像，120 帧 |
| 整体优化 | 9.98 FPS | 23.37 FPS | 0°、45°、90° 各 240 帧 |

答辩时把 **23.37 FPS** 标为离线回放整链吞吐，把 **18 个落点完全一致** 标为与基线的输出对照。实时持续处理和触台到出点延迟需要现场验收，落点准确率需要人工标注对照。

### 第二轮答辩口径

> 第一轮把各工序并行化以后，CPU 后处理的短时高峰仍会让采集停顿。第二轮在解码和球检测后各加入最多 4 帧的队列，保持帧序，把相同 1080p 实拍片段的帧处理循环从 25.80 提到 30.62 FPS，含片末复核的整链从 23.22 提到 27.04 FPS。三个机位共 720 帧，轨迹和落点输出逐字节一致。原生 720p 相机一分钟处理了 1,800 帧，时间戳未发现漏读。

指标分别对应离线回放、原生相机吃帧和触台到出点三个问题。相机试跑共输出 0 个落点，实打回合的出点延迟仍待验收。720p 同源回放对上 1080p 的 17/18 个落点，保留 1080p 作为精度对照。

[结构化实测报告](evidence.json) · [原始计时、预测和监测日志](board-runs.tgz)

## 原生相机与分辨率对照

沿用原来的 `384×216` FP16 引擎和逐帧双路检测。相机试跑直接读取 RealSense 的原生 1080p30 或 720p30。落点对照使用同一批三个机位的 720 帧，把 1080p 原帧在内存中缩到 720p，坐标统一折算回 1920×1080。相机吞吐与落点一致性各用对应的样本衡量。

最初只有一帧预读时，CPU 每帧后处理的 P95 可达约 130 ms，阶段间的等待传回了采集端。给解码和球检测各放一个容量为 4 的队列后，两个阶段可以继续推进，输出保持原帧序。队列满时生产者等待，V4L2 时间戳用来估计设备端未读帧。

| 1080p 回放，同样的 720 帧 | 帧处理循环 FPS | 含片末复核 FPS |
| --- | ---: | ---: |
| 一帧预读 | 25.80 | 23.22 |
| 容量 4 队列 | 30.62 | 27.04 |

同分辨率更换队列后，三个机位的球轨迹和落点文件逐字节一致。跨分辨率对照中，720p 匹配了 1080p 的 18 个落点中的 17 个。17 个落点帧号相同，原图坐标最大偏差 1.69 像素。720p 独有 3 个落点，1080p 独有 1 个，需看实拍标注复核。

| 原生相机，容量 4 队列，各处理 1,800 帧 | 帧处理循环 FPS | 从相机打开计时 FPS | 时间戳估计漏读 |
| --- | ---: | ---: | ---: |
| 1080p30 | 29.92 | 29.59 | 2 帧 |
| 720p30 | 29.95 | 29.63 | 0 帧 |

两轮原生相机试跑都在 MAXN 下完成，均输出 0 个落点。720p 从读完一帧到开始 CPU 后处理的 P95 为 135 ms。触台到最终出点仍需有击球的实机回合验收。全部试跑结束后板子恢复 25W。

[分辨率和队列对照数据](resolution-evidence.json) · [原始运行数据](resolution-runs.tgz)

## 30 FPS 性能余量

同一组三机位 1080p 回放，仍为每个角度 240 帧、每帧原图与镜像各计算一次。CUDA Graph 重放固定形状下的推理和数据传输流程。解码线程提前缩放和归一化球模型输入。合批候选还直接复用批次缓冲区的第一项，省去一份原图张量的复制。对照保留容量 4 的队列和六线程姿态复核。

| MAXN 方案 | 帧处理循环 FPS | 最慢机位循环 FPS | 含片末复核 FPS |
| --- | ---: | ---: | ---: |
| 本轮原运行时 | 29.69 | 28.27 | 26.35 |
| 两路分别使用 CUDA Graph | 32.04 | 30.80 | 28.13 |
| CUDA Graph，加解码线程预处理 | 34.56 | 33.28 | 30.00 |
| 上一项，加固定时钟 | 35.62 | 34.44 | 31.02 |
| 双路合批、CUDA Graph、解码线程预处理、固定时钟 | **36.89** | **35.52** | **31.95** |

> 最快配置的帧处理循环为 36.89 FPS，平均约 27.11 ms/帧，相对 30 FPS 的 33.33 ms 周期留出约 6.22 ms。含片末落点复核的速度为 31.95 FPS。18 个落点全部对齐到相同帧，最大坐标差 0.004 原图像素。逐字节一致的最快配置保留两路分别推理，帧处理循环为 35.62 FPS。

余量取自这组回放的平均吞吐。固定时钟的合批试跑中，GPU 温度采样峰值约 60.2 °C，板入口功率采样峰值约 22.0 W。试跑结束后恢复原时钟配置和 25W 模式。待实机有击球的回合验证持续负载与出点延迟。

[性能余量实测](runtime-evidence.json) · [原始计时、轨迹与功耗日志](runtime-runs.tgz)

## 官方公开验证集全量回归

2026-12-13 在 Orin NX 上复跑官方公开清单的全部 **15 段、2,109 帧、92 个计分落点**。源片按清单使用 1080p、25 FPS 和原始帧号。三组均使用 MAXN 固定时钟、容量 4 的队列、CUDA Graph、提前预处理、六线程姿态复核和逐帧双路检测。速度包含解码和片末复核，模型加载单独计时。落点按 ±1 帧、50 像素一对一匹配。

| 球模型输入和执行方式 | F1 | 命中 / 误报 / 漏报 | 帧处理循环 FPS | 整链 FPS |
| --- | ---: | ---: | ---: | ---: |
| 384×216，双路合批 | 0.7975 | 65 / 6 / 27 | 35.41 | **33.15** |
| 384×216，双路分开 | 0.7975 | 65 / 6 / 27 | 34.05 | 31.96 |
| 512×288，双路分开 | **0.9892** | 92 / 2 / 0 | 21.05 | 19.94 |

384×216 的两种执行方式报出的 73 个落点均能互相匹配，其中各有 2 个预测在评分时被忽略。27 个漏点中，45° 占 15 个。把球模型输入恢复到 512×288 后，92 个计分落点全部命中。对照将速度和召回的主要取舍定位到本轮的小尺寸推理配置。测试后已恢复原时钟和 25W 模式。

[全量结果汇总](official-public/summary.json) · [预测、计时、逐帧轨迹原始归档](official-public/board-runs.tgz)

## 复跑

板上工作目录为 `~/board-tests/net-review-84dca69`。`eagle_eye_replay.py` 是本目录 `replay.py` 的板端副本，同目录放置 `jetson_ball_runtime.py`。它复用该工作目录的 `benchmark.py`、现场素材和 TensorRT 引擎。输出目录由脚本创建，每轮使用一个新路径。

```bash
cd ~/board-tests/net-review-84dca69
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$HOME/china-mobile-pingpong/python_deps"
python3 eagle_eye_replay.py reference --frames 240 --output ./eagle-eye-reference
```

在同一个目录临时切换 MAXN 测候选，退出子 shell 后恢复原模式。

```bash
sudo -v
(
    prior=$(sudo nvpmodel -q | tail -n 1)
    trap 'sudo nvpmodel -m "$prior" </dev/null' EXIT
    sudo nvpmodel -m 0 </dev/null || exit
    python3 eagle_eye_replay.py three-stage --pose-threads 6 --frames 240 --output ./eagle-eye-candidate
)
cmp ./eagle-eye-reference/predictions.jsonl ./eagle-eye-candidate/predictions.jsonl
```

在同样的 MAXN 测试环境下，可以按以下命令复测相机输入和同源回放。

```bash
python3 eagle_eye_replay.py three-stage --pose-threads 6 --queue-depth 4 \
    --camera-index 4 --size 720p --angles 90 --frames 1800 --output ./camera-720p
python3 eagle_eye_replay.py three-stage --pose-threads 6 --queue-depth 4 \
    --size 1080p --frames 240 --save-track --output ./replay-1080p
python3 eagle_eye_replay.py three-stage --pose-threads 6 --queue-depth 4 \
    --size 720p --frames 240 --save-track --output ./replay-720p
```

在 MAXN 下复跑最快配置时，可临时锁定时钟。去掉 `jetson_clocks` 步骤即可测自动调频的运行方式。

```bash
sudo -v
(
    prior=$(sudo nvpmodel -q | tail -n 1)
    restore_dir=$(mktemp -d)
    trap 'if [ -f "$restore_dir/clocks" ]; then sudo jetson_clocks --restore "$restore_dir/clocks"; fi; sudo nvpmodel -m "$prior" </dev/null' EXIT
    sudo nvpmodel -m 0 </dev/null || exit
    sudo jetson_clocks --store "$restore_dir/clocks" || exit
    sudo jetson_clocks || exit
    python3 eagle_eye_replay.py batch-three-stage --pose-threads 6 --queue-depth 4 \
        --cuda-graph --prepare-ahead --size 1080p --frames 240 --save-track \
        --output ./runtime-headroom
)
```

同样的 MAXN 固定时钟环境下，完整官方清单通过 `--manifest` 进入。清单会提供每条视频的原分辨率、帧率和帧数。

```bash
python3 eagle_eye_replay.py batch-three-stage --pose-threads 6 --queue-depth 4 \
    --cuda-graph --prepare-ahead --manifest public-data/manifest.json --output ./official-fastest
python3 eagle_eye_replay.py three-stage --pose-threads 6 --queue-depth 4 \
    --cuda-graph --prepare-ahead --ball-input 512x288 --manifest public-data/manifest.json \
    --output ./official-full-size
```
