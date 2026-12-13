# 决赛历史交接说明

> 本文保留当时的环境、命令和工作计划。最新路径和状态见[当前交接说明](../../docs/HANDOFF.md)。

## 最终验收（2026-12-12）

最终版采用**网带复核方案**。官方默认入口在单张 RTX 4090 上两次全量复跑均为 **F1 1.0000**，92 个正确落点、0 个误报、0 个漏报，预测逐字节一致。两次速度为 **65.6 / 69.3 FPS**。五组压力测试的 F1 为 0.8786–0.9438，Nano 正视原片与遮挡组的预测均与台角擦边版一致。正式双卡环境和隐藏集成绩待平台验证。

[验收原始记录](../../submission/verification/verified_final.json) · [评测对照](../../submission/verification/round14/evaluation.csv) · [最终源码](../../submission/src/) · [下载覆盖包](https://huggingface.co/Vociepeak/ChinaMobile_pingpong/resolve/main/releases/final_stage/%E4%B9%92%E4%B9%93%E7%90%83%E5%86%B3%E8%B5%9B%E6%9C%80%E7%BB%88%E7%89%88-%E7%BD%91%E5%B8%A6%E5%A4%8D%E6%A0%B8.zip)

## V6 历史验收（2026-12-09）

- **当前候选是 V6**：官方公开验证集整体 F1 **0.9730**（90 正确 / 3 误报 / 2 漏报），0°、45°、90° 分别为 **0.9524 / 0.9744 / 0.9846**。V6 在 V5 上只加一条单帧断档弱转折恢复规则，公开集新增 1 个正确落点（v000094 f78），其余坐标零变化。
- **V6 在单张 RTX 4090 实例上两次完整复跑 65.5 / 66.6 FPS，预测逐字节一致，0 非法**。V4 执行路径的单/双卡预测逐字节一致性已在 r3-epoch200 public 上验证；V6 的双卡正式入口复跑尚未进行，提交前应补一次。
- **V5（0.9674）与 V4（0.9451）保留作回退候选**；V2、V3 只作历史对照。
- **剩余公开集错误**：漏报 v000028 f35（6 帧遮挡断档）、v000106 f158（远角擦边无转折）；误报 v000028 f66、v000038 f53、v000085 f21（后两个是手/拍击球投影到台面）。下一轮人工反馈循环优先用帧级证据决定是否动这些点。
- **压力集（V6 相对 V5）**：低照度、遮挡 A 持平；模糊 0.9071→0.9130、压缩 0.8814→0.8876、遮挡 B 0.9000→0.9061，无回归。
- **下一步流程**：把 V6 跑在实例上，逐帧标出错误（`video_id / frame_id / 坐标 / 类型`）反馈，按「小步修改 + 双门控」继续迭代。错误帧放大工具见 `results/round6/tools/make_montage3.py`。
- **未完成的历史方向**：低照度融合 `dim_vote` 的剩余压力组；`box_occlusion` 的发布复跑。与 V5/V6 压力集增益重叠，暂不优先。
- **实验环境**：本轮为单卡 RTX 4090 临时实例，ffmpeg NVDEC 不可用（软件解码）。上轮实例数据备份在本机 `Desktop/pp-backup-20261209`（含 V4 工程、public_data、训练产物与日志）。

## 先读什么

1. `archive/final_stage/README.md`：五轮候选、公开集结果、压力测试和暂停状态。
2. `archive/final_stage/results/verified_v5.json` 与 `round5/README.md`：V5 机器可读结果、覆盖包哈希、逐文件 SHA256、两次复跑、压力集对照和错误解剖。
3. `archive/final_stage/results/verified_v4.json` 与 `round4/`：V4 的历史验收记录和回退依据。
4. `experiments/pending/`：低照度融合、箱体遮挡、空间投票和轨迹恢复的源码及队列脚本。

## V6 交付产物

- 当前覆盖包：`releases/previous/乒乓球决赛候选V6-覆盖包.zip`，13 个文件，SHA256 `45937e5c375774de9251efa2083b1b07e2d8959e062ebf6f028ae4f5ed6d2c36`（本地交付产物，未入 Git）。
- 解压后的源码：`archive/final_stage/versions/verified_v6/participant/pingpang/participant/`；补丁 `archive/final_stage/patches/v5-to-v6.patch`。
- 两次单卡复跑：`archive/final_stage/results/round6/r6-v6-3/`、`r6-v6-4/`；压力集对照 `results/round6/stress/`；错误帧工具 `results/round6/tools/`。
- 上一轮覆盖包：`releases/previous/乒乓球决赛候选V5-覆盖包.zip`（12 文件，SHA256 `90dcde66dec4282d995ced8872e1c78e828d593bd517668067040cebdcfc4721`）；源码 `versions/verified_v5/`、复跑 `results/round5/`。
- 回退候选：V4 覆盖包 `releases/final_stage/乒乓球决赛候选V4-覆盖包.zip`，11 个文件，SHA256 `3b4930dbd9f0442811656ab03393571dcbd10f5798f54c1840779cf92da0c82d`；两次复跑在 `results/round4/r4-final-1/`、`r4-final-2/`。
- 暂停时源码：`releases/final_stage/乒乓球决赛待续实验源码.zip`，SHA256 `a750abef318ebeadc2018aa878ad387ba285cd9d4af503b0a7eea831c8260443`。
- 对照视频与 Hugging Face 验证记录：`validation/final_stage/`；`validation/CURRENT_DELIVERY.json` 的 `final_stage` 字段（V5/V6 尚未上传 HF）。

V6 是**覆盖包**，不是官方完整工程：内层 `participant/pingpang/participant/` 覆盖到官方决赛工程同名目录，保留官方 `core`、`run.py`、`validate.py` 和完整性锚点，入口仍是 `participant.solution:Solution`。双卡环境直接运行；单卡环境用 `nano_baseline/single_gpu.patch` 等价切换。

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
- 恢复：先把 `../../experiments/pending/v4-dim/participant/pingpang/participant/` 覆盖到实验基线的 participant 目录，再执行 `dim_queue.sh`。脚本会等待 `r4-final-open/score.json` 存在，然后按 public → 五个压力集 → OpenTTGames 顺序运行。

### 2. 箱体遮挡 `box_occlusion`

- 已完成：`r4-box-public` 0.9451、`r4-box-occlusion` 0.8284、`r4-box-blur` 0.9282；其余压力组也有结果。
- 未完成：`r4-box-final-1`、`r4-box-final-2`、`r4-box-final-occlusion`，即正式发布入口的重复验收。
- 恢复：`box_release_queue.sh` 等待 `r4-dim-open/score.json` 后，用 `release-r4-box/pingpang` 执行 `--check-solution`、两次完整复跑和遮挡复测。

### 3. 验收和取舍

- 只有**两次正式入口复跑预测逐字节一致**、`0` 非法、速度仍高于 50 FPS，并且公开集与压力集不劣于现有候选，才考虑替换。V6 已完成单卡两次复跑和公开集/压力集对照，双卡正式入口复跑待补。
- V6 的下一轮：把候选跑在实例上，人工逐帧标错误并反馈（建议 `video_id / frame_id / 坐标 / 类型`），我们用 `results/round6/tools/make_montage3.py` 复现证据后做小步定向修复。
- 当前剩余错误：v000028 f35（6 帧遮挡断档）、v000106 f158（远角擦边无转折）；v000028 f66、v000038 f53、v000085 f21。f53/f21 的视觉证据是手/拍击球，不能用纯轨迹规则安全抑制。
- `dim_vote`/`box_occlusion` 与 V5/V6 的压力集增益高度重叠，优先级下调；不要在未完成验收时和 V6 的 0.9730 混在一起汇报。
- 已放弃：`spatial_vote` 公开集 0.9231，低于 V3；`recovery_trace` 0.9333，与 V3 持平且无增量。

## 口径与风险

- 所有分数都是官方公开验证集本地复测，**不是隐藏测试成绩**，也不代表平台最终排名。
- 决赛落点 F1 占 51 分，速度占 9 分，50 FPS 以上速度满分；V6 在单卡软件解码实例上 65.5 FPS，仍高于 50，但官方环境的 GPU/解码可能不同，必须重测。
- 本轮单卡实例的 ffmpeg NVDEC 不可用；不能把本轮 65-68 FPS 直接当作官方速度分依据。
- 本阶段不继续 Jetson/INT8 边缘部署；nano 自采训练只服务端侧，不进比赛提交。
- 不要把 SSH、令牌、实例凭据、官方原视频或 GT 写入任何仓库。

## V6 历史恢复提示

```text
我在做中国移动 AI 技术赛道决赛「乒乓球多视角落点检测」。先读仓库里的
archive/final_stage/HANDOFF.md 和 archive/final_stage/README.md，不要从头重新设计方案。

当前候选是 V6：官方公开集 F1 0.9730（90/3/2），0/45/90 度为
0.9524/0.9744/0.9846；在单张 4090 上两次复跑 65.5/66.6 FPS，预测逐字节一致。
V6 只改后处理：V5 的边界落点恢复 + 轨迹跳变抑制，加一条单帧断档弱转折恢复；
源码在 versions/verified_v6/，结果与错误解剖在 results/round6/。V5 0.9674、V4 0.9451
保留作回退。

待办：在双卡环境跑一次 V6 正式入口复跑（预测应逐字节一致、0 非法、≥50 FPS）；
按人工反馈循环逐帧标错误（video_id/frame_id/坐标/类型），继续小步修复。
剩余公开集错误：v000028 f35、v000106 f158 两个漏报；v000028 f66、v000038 f53、
v000085 f21 三个误报（f53/f21 是手/拍击球投影到台面）。
nano 自采续训练只服务端侧部署，不要用它替换比赛候选（public 会掉点）。

任何替换 V6 的结论都必须经过两次正式入口复跑、0 非法、速度不低于 50 FPS，
并单独报告公开集和压力集变化。
```
