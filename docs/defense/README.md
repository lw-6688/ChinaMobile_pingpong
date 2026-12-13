# 鹰眼板端答辩记录

**12 月 13 日，第 26–30 轮**　保留 512×288 球模型和完整的按需镜像复核，RTMO-S 卷积改用 TensorRT FP16，CPU 处理动态解码。相同队列下，单个遮挡点的四帧姿态复核从 [1,223 ms](../../eagle_eye/benchmarks/pose-results/cpu-check/timing.json) 降至 [193 ms](../../eagle_eye/benchmarks/pose-results/gpu-check/timing.json)。增加按需台面补查后，同一个遮挡点连续回放六遍，检出次数从 2 次升至 6 次。[公开集 15 段](../../eagle_eye/benchmarks/pose-results/surface-public/score.json)为 33.33 FPS、F1 0.9892，95 条预测与第 25 轮 cached 逐字节一致，读帧至判定 P95 从 425 降到 347 ms，最长从 1,597 降到 603 ms。

**实际采集与录像推理**　D435i 采集 1080p30，读帧后送入预先录制的 Nano 三机位对打画面。[2,500 帧单遍对照](../../eagle_eye/benchmarks/README.md)未见采集时间戳缺口，命中 99、误报 10、漏报 24，F1 0.8534，含 1 个片尾命中。三个机位采集至写出 P95 分别为 434、316、371 ms。[priority](../../eagle_eye/benchmarks/pose-results/priority-public/score.json) 将 0° 降至 349 ms，但公开集多漏两球，继续选用 cached。

**持续负载**　[0° 连跑两分钟](../../eagle_eye/benchmarks/pose-results/surface-endurance/timing.json)的 3,600 帧中出现 1 次 66.72 ms 间隔，估计未读 1 帧。循环 29.95 FPS，写出 P95 为 447 ms，四遍均输出相同的 36 个落点。[板端采样](../../eagle_eye/benchmarks/pose-results/surface-endurance/load.json)显示 GPU 平均 72.19%、峰值 99%，平均整板输入功率 19.94 W。连续循环仅用于压测。Nano 三机位未触发人体复核，另用含遮挡的公开片段施压。测试结束已恢复 25W。现场实打到显示的延迟仍待测量。

**第 25 轮精度回归**　仅缓存球心并保留完整镜像复核的 [cached](../../eagle_eye/benchmarks/load-results/cached-public/score.json) 在公开集达到 32.94 FPS、F1 0.9892，预测文件与第 20 轮完全一致。下文用于相机压力测试的 [burst](../../eagle_eye/benchmarks/load-results/burst-public/score.json) 公开集为 33.82 FPS、F1 0.9838，少命中 1 个。两套配置各有 2 段低于 30 FPS。遮挡点仍可能等待超过 1 秒。

**12 月 13 日相机与推理联合压测**　[第 21–24 轮](../../eagle_eye/benchmarks/README.md)让 D435i 实际采集 1080p30 图像，在读帧后替换为预加载的 Nano 对打画面。0° 原设置在 900 帧中有 29 个时间戳缺口。复用球心、限制短时间内的额外镜像推理并预读 4 帧后，同段未见缺口，36 条落点预测完全一致，写出延迟 P95 从 372 降到 349 ms。

[连续两分钟 3,600 帧](../../eagle_eye/benchmarks/load-results/endurance/timing.json)采集时间戳未见缺口，逐帧循环 29.96 FPS，含相机开启和预热为 29.79 FPS。采集时间戳到落点写出中位 267 ms、P95 为 358 ms。[负载记录](../../eagle_eye/benchmarks/load-results/endurance/load.json)显示 GPU 平均 73.79%、采样峰值 99%，整板平均 19.63 W。以上为 MAXN 固定时钟测量，未覆盖现场实打、屏幕显示和持续人体姿态复核。

**12 月 13 日输入预处理更新**　[第 17–20 轮答辩记录](../../eagle_eye/benchmarks/README.md)对比了 126 段训练素材与自采三机位。自采画面偏暗偏蓝，球检测分支新增可选的 `INPUT_TRANSFORM=auto`，每段首帧符合条件时启用 1.30 倍增益，默认保留原图。Orin NX 固定时钟回放[自采 3,660 帧](../../eagle_eye/benchmarks/input-results/comparison.json)，F1 从 0.8487 升至 0.8621，整链从 33.52 升至 35.62 FPS，多命中 7 个、多误报 4 个。强制增益令公开集 F1 降至 0.9101，自动模式在[公开集 15 段](../../eagle_eye/benchmarks/input-results/auto-public/score.json)均保留原图，F1 0.9892，31.61 FPS。尚未验证新场地和相机实时击球。

**12 月 13 日在线出点更新**　Orin NX 16GB 采用 512×288、按需镜像与异步视觉复核。第 16 轮官方公开集在线回放 **31.69 FPS，F1 0.9892**，命中 92 个计分落点，误报 2 个，全部 95 条预测在逐帧处理时写出（1 条忽略）。读帧至判定中位 236 ms，P95 为 431 ms，最长 1.60 秒。5 段低于 30 FPS。

第 15 轮三机位 2,400 帧自采回放合计 **33.00 FPS**，117 个人工点命中 88 个，误报 6 个，漏报 29 个，F1 0.8341。94 条预测中 93 条随帧写出，1 条片尾补出。两组自采均未触发新增的视觉复核，尚无证据显示它改善了现场精度。详见[答辩迭代记录及各轮证据](../../eagle_eye/benchmarks/README.md)。

## 片末复核对照

Orin NX 在官方公开验证集 15 段、2,109 帧上保持球模型 512×288，按需镜像与补光提前退出（balanced）将原双路整链 **19.94 FPS** 提高到 **30.34 / 30.17 FPS**。两次命中全部 92 个计分落点，有 2 个误报，F1 **0.9892**。两轮各有 6 段低于 30 FPS。测试使用 MAXN 固定时钟，速度计入解码和片末复核。

增加下落轨迹保护（continuity）后，公开集为 **29.66 FPS**，F1 **0.9892**。三机位 Nano 自采 720 帧整链从 **18.97 提到 28.47 FPS**，与原双路预测文件相同。37 个人工点中命中 21 个，误报 3 个，漏报 16 个，F1 **0.6885**。这批短片和公开集均用于调试。详见[按需镜像回归数据](../../eagle_eye/benchmarks/adaptive-results/summary.json)。

## 原生相机

两轮纯采集共 11 次缺口均与 NVMe 所在 PCIe 端口非致命错误计数上升重叠。分开 USB 中断和推理进程与 CPU 0 的负载后，1080p30 带推理试跑 1,800 帧未见缺口，3,600 帧估计缺 6 帧。PCIe 异常仍存在，需单独排查。相机试跑未检出落点，实打延迟待验收。测试后已恢复中断分配、原时钟和 25W 模式。
