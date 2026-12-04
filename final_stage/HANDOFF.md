# 决赛阶段交接说明

最后更新：2026-12-04（V4 已验证，实验暂停）
阶段：2026 中国移动 AI 技术赛道决赛，乒乓球多视角落点检测

## 一分钟状态

- **唯一已验证候选是 V4**：官方公开验证集整体 F1 **0.9451**（86 正确 / 4 误报 / 6 漏报），0°、45°、90° 分别为 **0.9524 / 0.9211 / 0.9688**。双 RTX 4090 两次完整复跑 **69.8 / 66.6 FPS**，预测逐字节一致，按较慢一次 **66.6 FPS** 报告。
- **V2、V3 只作为历史对照**，不是当前提交候选。
- **未完成**：低照度融合 `dim_vote` 的剩余压力组；`box_occlusion` 的两次发布复跑和遮挡复测。两组都还没有达到 V4 的正式验收等级。
- **实验环境**：当次使用临时双卡 RTX 4090 实例，实验目录在 `/root/pingpong-finals`。连接凭据不写入仓库，由项目负责人单独提供。实例回收后，官方决赛基础工程需要重新获取，不能只靠本仓库恢复完整运行环境。

## 先读什么

1. `final_stage/README.md`：四轮候选、公开集结果、压力测试和暂停状态。
2. `final_stage/results/verified_v4.json`：机器可读结果、V4 覆盖包哈希、逐文件 SHA256 和两次复跑。
3. `final_stage/results/round4/第四轮实验对照.csv` 与 `暂停时完整评测清单.csv`：所有第四轮运行和已完成的 25 次评测。
4. `final_stage/source/pending_experiments/`：低照度融合、箱体遮挡、空间投票和轨迹恢复的源码及队列脚本。

## 当前候选与产物

- 已验证覆盖包：`releases/final_stage/乒乓球决赛候选V4-覆盖包.zip`，11 个文件，SHA256 `3b4930dbd9f0442811656ab03393571dcbd10f5798f54c1840779cf92da0c82d`。
- 解压后的源码：`final_stage/source/verified_v4/participant/pingpang/participant/`。
- 两次正式复跑：`final_stage/results/round4/r4-final-1/`、`r4-final-2/`。
- 暂停时源码：`releases/final_stage/乒乓球决赛待续实验源码.zip`，SHA256 `a750abef318ebeadc2018aa878ad387ba285cd9d4af503b0a7eea831c8260443`。
- 对照视频：Hugging Face 的 `validation/final_stage/videos/`。
- Hugging Face 验证记录：`validation/final_stage/`；`validation/CURRENT_DELIVERY.json` 的 `final_stage` 字段。

V4 是**覆盖包**，不是官方完整工程：内层 `participant/pingpang/participant/` 覆盖到官方决赛工程同名目录，保留官方 `core`、`run.py`、`validate.py` 和完整性锚点，入口仍是 `participant.solution:Solution`。需要两张可用 GPU。

## 已用运行入口

在当次实例上的命令顺序：

```bash
cd /root/pingpong-finals
export PINGPONG_TASK=/root/pingpong-finals/release-r4/pingpang

bash run_release.sh --check-solution >r4-final-check.log 2>&1
bash run_release.sh r4-final-1
bash run_release.sh r4-final-2
PINGPONG_INPUT=/root/pingpong-finals/stress-occlusion bash run_release.sh r4-final-occlusion
PINGPONG_INPUT=/root/pingpong-finals/openttgames bash run_release.sh r4-final-open
```

`run_release.sh` 会写 `runs/<名称>/` 下的 `predictions.jsonl`、`score.json`、`run_status.json`、`log.txt` 和 `validation.txt`。复跑前后都要检查 `--check-solution` 通过、预测 SHA256 一致、`n_errors=0`。速度按完整解码、推理和后处理总耗时计，不剔除阶段。

## 待续实验

### 1. 低照度融合 `dim_vote`

- 已完成：`r4-dim-public`，F1 0.9451、86/4/6、69.7 FPS。
- 暂停在：`r4-dim-dark`，15 段中只完成前 5 段（最后一条日志到 v000037），没有 `score.json`。
- 未运行：dim 的遮挡 A/B、模糊、压缩和 OpenTTGames。
- 方法：暗画面下对原图/翻转热图的多通道质心做一致性中值，并在球台轮廓缺失时复用箱体遮挡证据。
- 恢复：先把 `source/pending_experiments/v4-dim/participant/pingpang/participant/` 覆盖到实验基线的 participant 目录，再执行 `dim_queue.sh`。脚本会等待 `r4-final-open/score.json` 存在，然后按 public → 五个压力集 → OpenTTGames 顺序运行。

### 2. 箱体遮挡 `box_occlusion`

- 已完成：`r4-box-public` 0.9451、`r4-box-occlusion` 0.8284、`r4-box-blur` 0.9282；其余压力组也有结果。
- 未完成：`r4-box-final-1`、`r4-box-final-2`、`r4-box-final-occlusion`，即正式发布入口的重复验收。
- 恢复：`box_release_queue.sh` 等待 `r4-dim-open/score.json` 后，用 `release-r4-box/pingpang` 执行 `--check-solution`、两次完整复跑和遮挡复测。

### 3. 验收和取舍

- 只有**两次正式入口复跑预测逐字节一致**、`0` 非法、速度仍高于 50 FPS，并且公开集与压力集不劣于 V4，才考虑替换 V4。
- `dim_vote` 目前只在公开集有单次结果；`box_occlusion` 在遮挡 A 和模糊上有增益，但还没有完成发布复跑。两者都必须单独补全，不能把未完成运行和 V4 的 0.9451 混在一起汇报。
- 已放弃：`spatial_vote` 公开集 0.9231，低于 V3；`recovery_trace` 0.9333，与 V3 持平且无增量。

## 口径与风险

- 所有分数都是官方公开验证集本地复测，**不是隐藏测试成绩**，也不代表平台最终排名。
- 决赛落点 F1 占 51 分，速度占 9 分，50 FPS 以上速度满分；V4 的较慢复跑 66.6 FPS 有约 16.6 FPS 余量，但新实例的 GPU、解码和后处理环境可能不同，必须重测。
- 本阶段不继续 Jetson/INT8 边缘部署；按 Issue #2 的约定走原始双卡路线。
- 不要把 SSH、令牌、实例凭据、官方原视频或 GT 写入任何仓库。

## 给接手 Agent 的启动提示词

```text
我在做中国移动 AI 技术赛道决赛「乒乓球多视角落点检测」。先读仓库里的
final_stage/HANDOFF.md 和 final_stage/README.md，不要从头重新设计方案。

当前已验证候选是 V4：官方公开集 F1 0.9451（86/4/6），双 RTX 4090 两次
69.8/66.6 FPS，预测逐字节一致；V2、V3 只作历史对照。决赛落点 F1 占 51 分，
速度占 9 分，50 FPS 以上速度满分。本阶段只走原始双卡路线，不做 Jetson。

暂停时剩两个未完成方向：dim_vote 低照度融合（public 已完成，dark 只跑了
5/15 段）和 box_occlusion 的发布复跑。源码和队列脚本在
final_stage/source/pending_experiments/，完成记录和剩余清单在
final_stage/results/round4/。

先核对当前实例和官方决赛工程是否还在，再决定是否恢复这两组实验；如果实例
已回收，先说明重建基线需要哪些官方文件。任何替换 V4 的结论都必须经过两次
正式入口复跑、0 非法、速度不低于 50 FPS，并单独报告公开集和压力集变化。
```
