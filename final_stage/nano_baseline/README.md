# Nano 白球实拍与 V4 基线

2026-12-09 在三段自采 Nano/RealSense 视频上完成 V4 训练前基线。视频为 1080p、约 30 FPS，每段 5,400 帧。CVAT 共保存 691 个台面落点和三个四角轮廓，排除待确认的遮挡后有 690 个计分落点。白球评测覆盖 0°、45° 全片和 90° 原片第 1600–5399 帧。

| 机位 | 有效人工点 | 命中 | 误报 | 漏报 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0° | 233 | 123 | 8 | 110 | 0.6758 |
| 45° | 258 | 213 | 12 | 45 | 0.8820 |
| 90° | 199 | 176 | 2 | 23 | 0.9337 |
| 总体 | 690 | 512 | 22 | 178 | 0.8366 |

按同一视频、帧差 ≤1、原图欧氏距离 ≤50 像素做一对一匹配。人工点涵盖可辨认的台面反弹，包括连续低弹跳。撞网和滚动留空。现场应用的每拍对侧首落点另行计分。

178 个漏报中有 149 个在 ±2 帧、50 像素内仍能找到球轨迹。这个统计用于筛选反弹判定和台面过滤的错例。相隔 6 帧内有另一次标注的 116 个落点只命中 24 个。完整指标和匹配容差对照见 [score.json](score.json)。

## 本地复跑

正式双卡 V4 的源码和验证结果见[决赛记录](../README.md)。本地实拍使用 RTX 3060 Laptop GPU、PyTorch 2.6.0+cu118、FP16 与 GPU 解码，原图和翻转共用一张卡。权重来源为 V4 原始 ONNX，球检测模型 SHA-256 为 `a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543`，球台模型 SHA-256 为 `1606965f379e25eaf99761b0cc1e11bc93ae9ac18887ebc63c84ae9058c091e0`。

`v000001`、`v000038`、`v000095` 三段公开样片的 28 个预测帧号与历史双卡结果一致，坐标差最大约 1.96 像素。本地实拍全程约 30.4 FPS，计时包括解码、推理和后处理。

需要已有的官方 `pingpang` 任务目录、V4 内层覆盖文件和两份 ONNX 权重。选择一个可丢弃的本地任务副本应用补丁。Python 环境需要 CUDA 版 PyTorch、ONNX、ONNX Runtime、`onnx2torch==1.5.15`、NumPy、SciPy 和 OpenCV。FFmpeg 需支持 CUDA 解码。

```bash
repo=/path/to/ChinaMobile_pingpong
nano_tools="$repo/final_stage/nano_baseline"
cd /path/to/pingpang-v4-working-copy
cp -a "$repo/final_stage/source/verified_v4/participant/pingpang/participant/." participant/
git apply "$nano_tools/single_gpu.patch"
cp "$nano_tools/local_v4.py" participant/
python3 run.py --input /path/to/nano-manifest-dir --output /path/to/run \
    --solution participant.local_v4:Solution --decoder gpu
python3 "$nano_tools/score_nano.py" --pred /path/to/run/predictions.jsonl \
    --gt /path/to/cvat-landing-labels.jsonl
```

输入目录的 `manifest.json` 使用官方 runner 格式。视频 ID 用 `nano_00deg`、`nano_45deg`、`nano_90deg`，帧率字段为 30，保留原视频从零开始的帧号。CVAT 落点导出后每行保留 `video_id`、`frame_id`、`x`、`y` 和可选布尔值 `valid`。`score_nano.py` 按配置过滤帧后，复用仓库的 `tools/pp_eval.py` 做分视角和总体计数。

## 待开始的训练

拟定切分见 [training_split.json](training_split.json)。Nano 按原片连续回合分为约 60% 训练、20% 验证和 20% 留出，可计分落点数为 412 / 136 / 142。90° 白球从第 1600 帧开始，45° 第 173–175 帧和 0° 第 3884–3886 帧暂不计分。另一背景的 iPhone 视频留作跨设备验证。

1. 固定 V4 球模型，使用训练区间的已保存轨迹和落点标注，优先处理 0°、短间隔反弹、网边和台面过滤。用碰网、碰拍和滚动片段检查误报。
2. 在验证集比较总体 F1、0° 召回和各机位误报。选定候选后跑 Nano 留出和官方公开集，并记录完整运行速度。
3. 如果轨迹缺失仍是主要瓶颈，在训练区间补连续三帧的球心和不可见标签。先用小学习率微调球模型末端，再做与第一轮的落点对照。本地使用 ONNX 转 PyTorch 验证过末层能够反向传播。

原视频、CVAT 真值、逐帧轨迹和对照视频保存在本地素材与实验目录。
