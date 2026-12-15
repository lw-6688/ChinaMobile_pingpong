# 中国移动决赛 · 乒乓球落点检测

[决赛提交](submission/README.md) · [鹰眼板端](eagle_eye/README.md) · [答辩记录](docs/defense/README.md) · [交接说明](docs/HANDOFF.md)

## 快速导航

| 任务 | 入口 |
| --- | --- |
| 核对双任务提交 | [乒乓球 V3 与篮球第十一轮](submission/joint/README.md) · [清单](submission/joint/SHA256SUMS) · [实测](submission/joint/results.json) · [材料核对](docs/competition/决赛交付核对.md) |
| 开发 Orin NX 实时落点系统 | [推理代码](eagle_eye/src/) · [启动脚本](eagle_eye/scripts/run_adaptive.sh) · [测试](eagle_eye/tests/) |
| 准备答辩 | [赛题](docs/competition/赛题详情.md) · [决赛赛制](docs/competition/决赛赛制通知.md) · [决赛评分规则](docs/competition/决赛评分规则.md) · [评分口径](docs/competition/评分口径说明.md) · [技术说明](docs/technical/README.md) · [逐轮实验与证据](eagle_eye/benchmarks/README.md) |
| 云端赛后复盘 | [Python 服务](cloud_review/README.md) |
| 复跑算法实验 | [实验索引](experiments/README.md) · [公共评分器](tools/pp_eval.py) |
| 查找覆盖包 | [本地目录与下载方式](releases/README.md) |
| 查阅历史 | [初赛完整工程](archive/preliminary/README.md) · [决赛历轮结果与补丁](archive/final_stage/README.md) |

## 结果怎么读

12 月 15 日在双 RTX 4090 开发实例上，官方联合入口两轮公开集测试均通过。乒乓球 V3 的 F1 为 **1.0000**，66.1 / 64.9 FPS。篮球第十一轮严格口径 IDF1 为 **0.8993**、MOTA 为 **0.8228**，75.3 / 65.3 FPS。两轮预测分别逐字节一致。开发实例 CPU 为 AMD EPYC 7513，赛题指定 Intel，隐藏集结果待平台评测。

鹰眼第 20 轮在 Orin NX 上启用自动提亮后，自采 3,660 帧回放 F1 为 **0.8621**，速度为 35.62 FPS。公开集回放 F1 为 **0.9892**，速度为 31.61 FPS。两组数据均参与过开发，现场实打效果待验证。

[第 21–25 轮联合压测](eagle_eye/benchmarks/README.md)保留真实相机取流，让模型处理 Nano 录像。burst 连续 3,600 帧未见时间戳缺口，采集至写出延迟 P95 为 358 ms。公开集上 burst 少命中 1 个落点，保留完整复核的 cached 以 32.94 FPS 复现第 20 轮的全部预测。

[第 26–30 轮](docs/defense/README.md)将姿态卷积移到 GPU，按需补查台面。cached 公开集 33.33 FPS、F1 0.9892，读帧至判定最长耗时降到 603 ms。相机取流配合 Nano 三机位录像推理，2,500 帧未见时间戳缺口。另跑 0° 两分钟，3,600 帧出现 1 次缺口，写出延迟 P95 为 447 ms。
