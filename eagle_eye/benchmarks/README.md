# 鹰眼 Orin NX 识别提速

[板端部署与测试](../README.md) · [答辩摘要](../../docs/defense/README.md)

下文保留各轮板上工作目录与命令。板端使用同目录部署时，将 `src/` 下所有 Python 文件与启动脚本放在一起。仓库内的评分示例以本记录所在目录为工作目录。

## 当前答辩结论（第 20–30 轮）

> 建议用 cached、自动提亮、混合姿态推理和按需补查台面做下一次现场测试。第 27 轮公开集 33.33 FPS，预测与第 20 轮逐字节相同，读帧至判定最长耗时由第 25 轮的 1.60 秒降到 0.60 秒。第 28 轮 D435i 真实采集配合 Nano 三机位录像推理，2,500 帧未见采集时间戳缺口，合计 99 / 10 / 24。第 29 轮 priority 更快，但公开集漏掉两球，保留为实验选项。

> 第 24 轮在真实 D435i 采集节奏下，球检测处理预加载的 Nano 对打录像。0° 900 帧连续循环 4 次，3,600 帧采集时间戳未见缺口，逐帧循环 29.96 FPS，采集时间戳至写出落点 P95 为 358 ms。没有覆盖现场实打到屏幕显示的完整延迟。

> 在 Orin NX 16GB 上保留 512×288 球模型，按需启用台角、遮挡和手腕复核。第 20 轮可选自动提亮在自采 3,660 帧上将 F1 从 0.8487 提至 0.8621，整链从 33.52 提至 35.62 FPS，代价是多 4 个误报。公开集 15 段自动保留原图，F1 0.9892，31.61 FPS。

这是 MAXN 固定时钟下的开发集回放。自动模式下公开集 15 段中 6 段低于 30 FPS。实机相机试跑没有击球事件，不能由此推断触台到显示的实际延迟。自采和公开集均用来调整过算法。

## 答辩迭代记录

| 迭代 | 问题和做法 | 板端证据与取舍 |
| --- | --- | --- |
| 1 | 串行处理改为解码、球检测、后处理三级流水线，并调整功耗和姿态线程 | 三机位 720 帧整链 9.98 → 23.37 FPS，18 条预测相同 |
| 2 | 后处理偶发停顿阻塞采集，阶段间缓存 4 帧 | 同轮回放 23.22 → 27.04 FPS。720p30 相机 1,800 帧未见漏读，期间无落点 |
| 3 | CUDA Graph、提前预处理、锁频与合批 | 小尺寸三机位整链 31.95 FPS。官方公开集 33.15 FPS，但漏了 27 个计分落点 |
| 4 | 恢复 512×288，对比全双路、取消常规镜像和按需补票 | 公开集全双路 19.94 FPS、零漏报。关掉常规镜像提到 34.26 FPS，漏 8 个。按需补齐弱帧 27.24 FPS，预测与全双路一致 |
| 5 | 逐次补票、补光首路失败后提前退出 | balanced 两轮 30.34 / 30.17 FPS，公开集 F1 0.9892。三机位实拍少报正视 1 个落点 |
| 6 | 连续下落后短暂保护轨迹 | continuity 在公开集 29.66 FPS。实拍 720 帧 28.47 FPS，恢复原双路全部 24 条预测。37 个人工点仍漏 16 个 |
| 7 | 把落点判断移到逐帧循环，在主落点后检查 4–6 帧内的低弧线 | 5 帧等待的初版在同一 720 帧命中 24，误报 4，漏报 13，F1 0.7385。发现提前判定和片尾遗漏 |
| 8 | 改为等待 6 帧，检查离台方向并处理片尾 | 独立在线回放 32.52 FPS，28 / 3 / 9，F1 0.8235。另取不重叠的 1,680 帧对照，在线 60 / 2 / 20，片末 56 / 2 / 24 |
| 9 | 减少缓存，比较速度和出点延迟 | 两段队列同为 4、2、1 时，720 帧预测逐字节相同，速度依次为 32.52、30.26、28.87 FPS。读帧至判定的中位耗时从 371 降至 280 ms |
| 10 | 解码预读 1 帧，检测结果缓存 4 帧。区分 4、6、9 帧等待 | 720 帧 32.29 FPS，预测计分不变，中位耗时降到 233 ms。新增 1,680 帧 33.31 FPS，中位 205 ms，误报从 2 增加到 3 |
| 11 | 修正透视条件下的误判。投影仍向下时，只有横向运动也明显减速才延期复核。高速横移不抢先出点 | 官方公开集 31.80 FPS，命中从第 10 轮的 84 提至 90，F1 0.9730。新增实拍误报仍为 3，45° 第 4931 帧待复核 |
| 12 | RealSense 采集复测，对比队列深度、分辨率、纯抓帧和固定曝光 | 720p30 两轮各 900 帧均有约 30 帧缺口。纯抓帧也出现约 200 ms 的间隔。当前不能承诺现场零丢帧 |
| 13 | 同时采集 D435i 元数据计数器、V4L2 序号、主机单调时钟、PCIe 非致命错误计数 | 720p 两轮各 600 帧出现 11 个缺口，均与错误计数上升重叠。增加 V4L2 缓冲仍有缺口 |
| 14 | 把 USB 中断从 CPU 0 临时移到 CPU 2，再让推理进程使用 CPU 1–7 | 纯抓帧两种分辨率各 600 帧都连续。1080p 完整链路 1,800 帧一次未见时间戳缺口。PCIe 异常仍须单独处理 |
| 15 | 遮挡和疑似击拍交给独立 CPU 线程复核，疑似台角接触从近期缓存补取第二个台面轮廓 | 公开集 31.74 FPS，含片尾 92 / 2 / 0，F1 0.9892。两条预测等到片尾才发出，最长等待 1.76 秒 |
| 16 | 遮挡复核首帧已经排除所有人体时提前退出，保留通过候选的全部证据要求 | 躯干姿态推理从 8 帧降到 5 帧，公开集预测逐字节一致，95 条均在逐帧处理时发出。仍有 4 条等待超过 6 帧 |
| 17 | 对照官方训练划分与自采三机位，在球检测输入端单独试验提亮、校色、两者叠加和区域平均缩放 | 720 帧中原图和 Gamma 提亮同为 28 / 3 / 9，校色降至 22 / 3 / 15，区域平均多 3 个误报 |
| 18 | 比较 Gamma 提亮和固定曝光增益，记录投票后的球心，分开检查球心覆盖与落点得分 | 自采 2,400 帧，原图 F1 0.8341，Gamma 0.8411，增益 0.8402。原图漏报 29 个中有 19 个能匹配球心 |
| 19 | 固定参数，在同场地不重叠的 1,260 帧复核，再检查跨场景表现 | 1.30 倍增益从 55 / 2 / 14 提至 58 / 2 / 11，F1 从 0.8730 提至 0.8992。三组自采合计多命中 7 个、多误报 4 个 |
| 20 | 公开集强制增益掉分，改为每段首帧判断是否匹配偏暗偏蓝的采集条件 | 自采验证三段启用增益，公开集 15 段保留原图，公开集 F1 恢复到 0.9892，整链 31.61 FPS |
| 21 | 保留真实相机采集，让模型处理 Nano 录像，观察有球时的流水线积压 | 0° 900 帧原配置出现 29 个时间戳缺口。将预读深度从 1 调至 8 后剩 2 个，但出点 P95 升至 448 ms |
| 22 | 比较限制镜像重试与缓存投票球心 | 严格限制少命中 2 个。缓存球心配合 8 帧预读两轮都无缺口，预测与原配置相同，P95 约 433 ms |
| 23 | 缓存球心，允许短时连续镜像，限制持续高负载，预读 4 帧 | 0° 900 帧无缺口，36 条预测与原配置逐字节一致，出点 P95 为 349 ms。另测 45°、90° 各 800 帧 |
| 24 | 同一进程连续两分钟取流并处理 4 遍 0° 对打，核对是否积压 | 采集 29.98 FPS，逐帧循环 29.96 FPS，程序计入打开相机及预热后 29.79 FPS。GPU 平均 73.79%，采样峰值 99% |
| 25 | 在公开集复查两种策略对困难样本的影响 | burst 漏掉 1 个落点。cached 保留 92 / 2 / 0，预测与第 20 轮逐字节相同，平均 32.94 FPS |
| 26 | 分解姿态复核排队、计算和按序发布耗时，将 RTMO-S 卷积移到 GPU | 同一遮挡点的四帧复核从 1,223 降至 193 ms。单靠加速仍有采集缺口 |
| 27 | 连续回放发现台面采样时机影响遮挡点，按需补查近期不同帧 | 第 35 帧遮挡点在六遍中从检出 2 次到 6 次。公开集 33.33 FPS，92 / 2 / 0 |
| 28 | D435i 相机取流，模型分别处理三机位 Nano 录像 | 900 + 800 + 800 帧未见时间戳缺口，写出 P95 分别为 434、316、371 ms |
| 29 | 将补光重试计入镜像预算，优先保护连续下落 | 0° 写出 P95 降至 349 ms，公开集 34.56 FPS，但仅 90 / 2 / 2 |
| 30 | 以保留完整镜像复核的 cached 连跑 0° 两分钟 | 3,600 帧出现 1 次 66.72 ms 间隔，估计未读 1 帧。逐帧循环 29.95 FPS，写出 P95 为 447 ms |

表中三项计数依次为命中、误报、漏报。前六轮速度均含片末复核。第七轮起区分在线输出和片末复核，独立在线模式不执行片末姿态和网带复核。实拍一致性指与对应基线输出对照，精度另按标注计算。

### 第 30 轮，现场候选配置连续压测

沿用第 28 轮配置，连续处理 4 遍 0° 的 900 帧录像。见[计时](pose-results/surface-endurance/timing.json)、[落点日志](pose-results/surface-endurance/online.jsonl)和[负载](pose-results/surface-endurance/load.json)。D435i 采集 29.97 FPS，逐帧循环 29.95 FPS，计入相机开启及预热后 29.78 FPS，排除模型初始化和录像预加载。第 1,655 号采集索引出现 66.72 ms 时间戳间隔，估计未读 1 帧。本轮没有同步的总线错误计数，无法确定缺口原因。

每遍均输出 36 条，扣除循环偏移后帧号和坐标均与单遍一致，最后一条片尾补出。录像仅在相机读帧成功后前进一步，不能据此推断相机漏读时现场落点仍能保留。四遍采集至判定中位分别为 272、273、274、270 ms，未见逐遍积压。全部 144 条采集至写出中位 272 ms、P95 为 447 ms、最长 493 ms。

232 次板端采样中，GPU 平均 72.19%、峰值 99%，CPU 平均 16.56%，VDD_IN 平均 19.94 W、峰值 22.13 W，结温峰值 67.72 ℃。系统 RAM 峰值 9,274 MB，包含约 5.21 GiB 的录像缓存。第 24 轮 burst 有更低的延迟，但在第 25 轮公开集漏检。保留 cached 作为精度优先候选，长时采集仍需跟踪缺口。试验后核实恢复 25W、GPU 306–408 MHz、USB 中断 CPU 0–7，采样进程已退出。

### 第 26–29 轮，姿态复核、台面采样与出点延迟

2026-12-13 在 Orin NX 16GB 上保持 MAXN 固定时钟、进程绑定 CPU 1–7，相机试验将 USB 中断分配到 CPU 2。球检测输入保持 512×288，启用自动提亮和在线视觉复核。配置及命令见[部署说明](../README.md)。[实验数据](pose-results/)保留逐次判定、分阶段计时、评分及相机试验的板端采样。部分板端日志的系统日期回到 1970 年，负载统计按每行首列的开机时间对齐同轮处理区间。

#### 第 26 轮，复现遮挡时的排队

Nano 三机位片段没有触发人体姿态推理，另取公开片段 `v000028` 的 101 帧。D435i 每读到一帧 1080p30 彩图，就送入一帧预加载的录像，原片 25 FPS，约加速 20%。每次单遍均输出相同的 3 个落点，计分 2 / 1 / 0。下表延迟只看第 35 帧，从采集时间戳到判定。

| 姿态与球检测 | 预读 / 相机缓冲 | 时间戳缺口次数 | 估计未读帧 | 第 35 帧延迟 |
| --- | --- | ---: | ---: | ---: |
| [CPU，cached](pose-results/cpu-check/timing.json) | 4 / 2 | 8 | 10 | 1,715 ms |
| [混合，cached](pose-results/gpu-check/timing.json) | 4 / 2 | 5 | 7 | 795 ms |
| [混合，burst](pose-results/gpu-burst/timing.json) | 4 / 2 | 3 | 3 | 726 ms |
| [混合，cached](pose-results/hybrid-queue/timing.json) | 8 / 6 | 0 | 0 | 826 ms |

原先第 35 帧的姿态复核占用 1,223 ms，第 52 帧还要先排队 509 ms，再计算 345 ms 才被拒绝。第 58、66 帧因按序发布多等了 637、523 ms。TensorRT 8.5.2 无法直接处理该权重的动态 TopK，改为 FP16 执行固定尺寸卷积，将 8 个特征张量交给 CPU 上的 ONNX Runtime 解码。相同队列下第 35 帧复核降至 193 ms，第 52 帧排队 0.2 ms，计算 44 ms。扩大缓存能吸收短时积压，也可能增加等待。

[10 帧关键点抽查](pose-results/pose-pairs.json)中两种实现检出人数相同，按肩部中点配对。双方置信度均达到 0.45 的 566 个关节在 640×640 网络坐标中平均相差 0.022 像素，最大 0.385 像素。抽查范围有限，不能保证所有输入数值等价。

#### 第 27 轮，连续回放与台面证据

同一进程连续读 6 遍，101 帧的循环长度使每 15 帧一次的台面采样落在不同位置。[cached](pose-results/hybrid-repeat/timing.json) 和 [burst](pose-results/burst-repeat/timing.json) 各输出 14 条，第 35 帧的遮挡点仅第 1、3 遍出现。启用 `REFRESH_SURFACE=1` 后，对缺失 4–8 帧后连续上升的候选，使用最近桌框在近期缓存中补查不同帧，仍要求两帧台面支持并通过原四帧躯干复核。

[补查结果](pose-results/surface-repeat/timing.json)共补查台面 18 次，16 次躯干复核拒绝 10 次，六遍都检出该遮挡点，合计输出 18 条。606 帧无时间戳缺口，逐帧循环 29.86 FPS，含开相机和预热 28.91 FPS。重复片段之间保留状态，接缝会影响轨迹，仅用于检查负载和采样稳定性。

#### 第 28–29 轮，实机对照

以下两组都使用混合姿态、台面补查、预读 8 帧和 6 个相机缓冲。每个机位单独启动，时间从 V4L2 采集时间戳算至 JSONL 写出并刷新。两组均未见时间戳缺口，各机位的预测文件逐字节相同。

| Nano 录像帧范围 | 命中 / 误报 / 漏报 | cached 循环 FPS | cached 写出 P95 | priority 循环 FPS | priority 写出 P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| [0° 4161–5060](pose-results/surface-nano0/score.json) | 30 / 6 / 8 | 29.88 | [434 ms](pose-results/surface-nano0/timing.json) | 29.89 | [349 ms](pose-results/priority-nano0/timing.json) |
| [45° 4473–5272](pose-results/surface-nano45/score.json) | 33 / 2 / 8 | 29.89 | [316 ms](pose-results/surface-nano45/timing.json) | 29.90 | [317 ms](pose-results/priority-nano45/timing.json) |
| [90° 4600–5399](pose-results/surface-nano90/score.json) | 36 / 2 / 8 | 29.90 | [371 ms](pose-results/surface-nano90/timing.json) | 29.90 | [369 ms](pose-results/priority-nano90/timing.json) |

合计 99 / 10 / 24，F1 0.8534，含 0° 片尾补出的 1 个命中。只算片尾前为 98 / 10 / 25。此处 2,500 帧的范围与第 20 轮 3,660 帧不同。两组均未触发躯干或手腕复核。

priority 每帧补充 0.4 次额外推理额度，最多积存 4 次。补光重试也扣额度，连续下落允许镜像提前使用最多 2 次额度。主路逐帧执行。[cached](pose-results/surface-repeat/load.json) 和 [priority](pose-results/priority-repeat/load.json) 在六遍遮挡压测中均无时间戳缺口，18 条预测相同，写出中位从 577 降到 244 ms，P95 从 814 降到 577 ms。GPU 平均占用从 84.13% 降到 78.26%，两者峰值均为 99%，VDD_IN 平均从 20.84 降到 19.69 W。

公开集另用文件回放，15 段 2,109 帧，预读 1 帧。下表延迟为读帧至判定。所有方案均未在片尾补点。

| 方案 | FPS | 低于 30 FPS 段数 | 命中 / 误报 / 漏报 | F1 | P95 / 最长 |
| --- | ---: | ---: | --- | ---: | --- |
| [第 25 轮 CPU](load-results/cached-public/score.json) | 32.94 | 2 | 92 / 2 / 0 | 0.9892 | 425 / 1,597 ms |
| [混合姿态](pose-results/hybrid-public/score.json) | 33.22 | 2 | 92 / 2 / 0 | 0.9892 | 353 / 605 ms |
| [混合姿态加台面补查](pose-results/surface-public/score.json) | 33.33 | 1 | 92 / 2 / 0 | 0.9892 | 347 / 603 ms |
| [再启用 priority](pose-results/priority-public/score.json) | 34.56 | 0 | 90 / 2 / 2 | 0.9783 | 337 / 539 ms |

前三组 95 条预测逐字节相同，其中 1 条忽略。priority 在 `v000001` 和 `v000019` 各漏 1 个落点，不能单凭三机位回放相同就替换 cached。开发集参与过调参，所有速度均为单轮测量，真实触台到屏幕显示仍待实测。

### 第 25 轮，含遮挡与击拍复核的回归

公开集单独进行文件回放，15 段共 2,109 帧，延迟从程序读到帧算至判定。两次测试均触发 2 次躯干复核、1 次手腕复核和 1 次台面补查。

| 方案 | 预读帧 | 命中 / 误报 / 漏报 | F1 | FPS | 低于 30 FPS 的片段 | 延迟 P95 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [第 20 轮](input-results/auto-public/score.json) | 1 | 92 / 2 / 0 | 0.9892 | 31.61 | 6 | 466 ms |
| [缓存完整复核](load-results/cached-public/score.json) | 1 | 92 / 2 / 0 | 0.9892 | 32.94 | 2 | 425 ms |
| [burst](load-results/burst-public/score.json) | 4 | 91 / 2 / 1 | 0.9838 | 33.82 | 2 | 473 ms |

burst 在 `v000019` 漏掉 1 个落点，`v000028` 第 35 帧遮挡点读帧到判定耗时 1.63 秒。缓存完整复核与第 20 轮预测文件 SHA-256 相同。优先使用 cached 做精度回归，burst 保留为实机压测候选，默认值不变。不同预读深度影响排队时间，每组速度仅为当次记录。测试结束后核实 25W 模式、GPU 时钟范围和 USB 中断分配均已恢复。

### 第 24 轮，连续两分钟测负载

在第 23 轮 burst、4 帧预读配置下，预加载 900 帧、连续循环 4 遍，中途不重置管线。拼接处可能产生非自然轨迹，故不重复计入精度。板上原始目录为 `adaptive-online-stress.q2uFxJ0A/results`。

- [计时记录](load-results/endurance/timing.json)显示 3,600 帧最大采集间隔 33.42 ms。采集到程序读到帧的中位数 35.9 ms，采集到该帧 CPU 处理完成的中位数 99.1 ms。144 条结果中 1 条等到结尾才发出。采集至 JSONL 写出并 flush 的延迟中位数 267.5 ms、P95 为 358.2 ms、最大 384.3 ms。
- [逐条判定日志](load-results/endurance/online.jsonl)按四个 900 帧区间统计，每段 36 条，采集至判定 P95 分别为 356、354、363、352 ms。没有观察到延迟随时间持续升高。该口径止于写入前。
- [232 次采样](load-results/endurance/load.json)取自[板端原始日志](load-results/endurance/tegrastats.log)。CPU 各核平均 16.61%，GPU 平均 73.79%、峰值 99%，整板输入功耗平均 19.63 W、采样峰值 21.46 W，最高结温 66.97°C。峰值为采样值。系统内存峰值 7,659 MB 包含约 5.21 GiB 录像缓存，[无缓存的空场试跑](load-results/live/load.json)峰值 2,141 MB。

### 第 21–23 轮，相机取流和真实对打推理同时运行

[复现步骤](../README.md)使用 Orin NX 16GB、MAXN 固定时钟、进程 CPU 1–7、USB 中断 CPU 2、D435i 1080p30、2 个 V4L2 缓冲和 4 帧推理结果队列。保持球模型 512×288、自动提亮和按需视觉复核。板端工作目录为 `~/board-tests/net-review-84dca69/eagle-load.LXu81BIr`。

[现场暗画面](load-results/live/timing.json)连续 1,800 帧没有时间戳缺口，也没有落点或镜像推理。对打压测在真实相机成功读帧后，使用预先解码的 Nano 录像替换 BGR 像素，保留相机取流开销。首帧选择沿用第 20 轮。各配置中 0° 均使用原片 4161–5060。相机时间戳间隔超过 1.5 帧算一次缺口，无法据此定位到具体丢帧环节。

表中延迟从对应帧的 V4L2 时间戳算到程序写出该落点并完成 JSONL flush，含片尾补发。没有计入传感器曝光前的时间、磁盘持久化或显示。FPS 取逐帧循环，包含最后补发和等待，排除模型初始化、录像预加载、相机打开和预热。

| 0° 方案与预读深度 | 估计缺帧 | 镜像次数 | 命中 / 误报 / 漏报 | 循环 FPS | 延迟中位 / P95 / 最大值 ms |
| --- | ---: | ---: | --- | ---: | --- |
| [原版 1](load-results/base/timing.json) | 29 | 221 | 30 / 6 / 8 | 28.95 | 267 / 372 / 391 |
| [原版 8](load-results/buffer/timing.json) | 2 | 221 | 30 / 6 / 8 | 29.81 | 277 / 448 / 534 |
| [严格限额 4](load-results/budget/timing.json) | 0 | 150 | 28 / 6 / 10 | 29.88 | 235 / 353 / 372 |
| [完整复核加缓存 8](load-results/cache/timing.json) | 0 | 221 | 30 / 6 / 8 | 29.88 | 271 / 434 / 478 |
| [缓存复测 8](load-results/cache2/timing.json) | 0 | 221 | 30 / 6 / 8 | 29.89 | 270 / 432 / 474 |
| [burst 4](load-results/burst4/timing.json) | 0 | 189 | 30 / 6 / 8 | 29.89 | 253 / 349 / 376 |

原版每次增加镜像票都重新扫描已有热图。缓存版每个目标帧只计算一次各通道球心，保留聚类和同分取舍顺序。严格限额最多积累 3 次镜像机会，每帧补 0.3 次。burst 把上限放宽到 4 次，每帧补 0.4 次，保留原图主推理。原版与 burst 的 0° 主检测阶段 P95 分别为 94.14 和 69.81 ms。复核差异可能改变其他视频的结果，默认策略仍为 continuity。

burst 单次 [45°](load-results/burst45/timing.json) 和 [90°](load-results/burst90/timing.json) 都运行 800 帧，均无时间戳缺口，延迟 P95 依次为 318 和 369 ms。三机位合计 2,500 帧，99 个命中、10 个误报、24 个漏报。压测按每个成功采集的帧推进一帧录像，能隔离计算和采集压力，无法复现现场缺帧后球真实移动的距离。三段都没有触发耗时的人体姿态复核。

### 第 20 轮，按拍摄条件选择是否提亮

把固定增益直接用于[公开集 2,109 帧](input-results/gain-public/score.json)，命中 / 误报 / 漏报变成 81 / 5 / 11，F1 从 0.9892 降到 0.9101，整链 30.82 FPS。决定保留原图为默认值，增加可选的 `INPUT_TRANSFORM=auto`。没有改动权重、球台与姿态输入。

自动模式只在每段首帧缩放后统计一次。亮度中位数在 75–105、P99 在 150–190、低饱和亮区至少 100 像素且其中 R−B 中位数 ≤ −15 时，球检测输入使用 1.30 倍增益。其余情况保留原图。亮区条件为 OpenCV 的 HSV 饱和度 < 48、灰度在 [140, 248)。参数依据本场地分布设定，运行时无需标签、机位或视频名。首帧被遮挡、曝光尚未稳定或中途改变灯光都可能导致选择失效。

在[自采验证 1,260 帧](input-results/auto-validation/score.json)中，三个机位均选择提亮，预测文件和固定增益逐字节一致，58 / 2 / 11，F1 0.8992，36.39 FPS。每段选择和判据可在 [timing.json](input-results/auto-validation/timing.json) 的 `input_profile` 查看。

另复跑 [720 帧](input-results/auto/score.json)和 [1,680 帧](input-results/auto-extra/score.json)，六段均启用增益，预测也与固定增益逐字节一致。[九段合并](input-results/comparison.json)后为 150 / 12 / 36，整链 35.62 FPS，最慢 31.77 FPS。对比原图，召回率 76.88% → 80.65%，精确率 94.70% → 92.59%。未镜像方向的额外曝光推理从 121 次降至 0，镜像窗口从 622 降至 499。

[自动模式公开集](input-results/auto-public/score.json) 15 段全部选择原图，预测与第 16 轮逐字节一致，92 / 2 / 0，F1 0.9892。整链 31.61 FPS，6 段低于 30 FPS，最慢 25.60 FPS。读帧至判定中位 239 ms，P95 为 466 ms。自动模式是在检查过两个数据集的表现后设计的，尚需跨场地、跨照明验证。

板端复测命令如下。目录与第 19 轮相同，`online-camera` 实拍运行需在首帧前稳定光照和曝光。此处只验证录制文件。

```bash
cd ~/board-tests/net-review-84dca69/eagle-color.3DNtFOMd
INPUT_TRANSFORM=auto VISUAL_REVIEW=1 taskset -c 1-7 bash run_adaptive.sh --maxn online-validation
INPUT_TRANSFORM=auto VISUAL_REVIEW=1 taskset -c 1-7 bash run_adaptive.sh --maxn online-public
```

### 第 17 轮，画面差异有多大

[抽样程序](../scripts/measure_inputs.py) 从[官方数据的项目训练划分](../../archive/preliminary/analysis/precision_plan/pingpang_training_split.json)取 126 段，每段等距取 3 对相邻帧。自采三条原片逐条校验 SHA-256，每条取 30 对。比较对象是手头训练素材，无法据此确定原始球模型预训练时见过的全部数据。下表给出[缩至 512×288、归一化前的逐帧统计中位数](input-results/distribution.json)，使用 0–255 标度。

| 样本 | 亮度 P10 / P50 / P90 / P99 | 低饱和亮区 R−B | 平坦块标准差 | 平坦块相邻帧绝对差 |
| --- | ---: | ---: | ---: | ---: |
| 训练 378 对 | 42 / 120 / 154 / 225 | +3 | 0.97 | 0.00 |
| 自采 0° | 21 / 93 / 139 / 166 | −31 | 1.44 | 1.31 |
| 自采 45° | 25 / 90 / 143 / 174.5 | −28 | 1.56 | 1.31 |
| 自采 90° | 31 / 88 / 147.5 / 177 | −25 | 1.79 | 1.51 |

自采画面更暗，亮区偏蓝。各场地背景和构图不同，低饱和亮区也可能含有彩色物体。平坦块取亮度均值在 24–230 内的 8×8 块中标准差最低的四分之一。纹理、运动与编码都会影响差值，训练片帧差中位数为 0 也不能解释为无噪声。

只改球检测 RGB 输入。每种颜色曲线在启动时与 ImageNet 归一化合并为一张查找表，三帧窗口共用，原图仍供台面与姿态复核使用。保留原有漏检时的曝光重试。下表采用相同的 Orin NX、MAXN 固定时钟、CPU 1–7、TensorRT FP16 引擎和第 16 轮在线规则。落点按原片 ±1 帧、50 像素一对一匹配，含片尾补发。三机位各 240 帧。

| 处理 | 命中 / 误报 / 漏报 | F1 | 整链 FPS | 缩放和归一化 ms/帧 |
| --- | --- | ---: | ---: | ---: |
| [原图](input-results/raw/score.json) | 28 / 3 / 9 | 0.8235 | 32.23 | 2.20 |
| [Gamma 0.80](input-results/light/score.json) | 28 / 3 / 9 | 0.8235 | 32.02 | 2.16 |
| [提红降蓝](input-results/warm/score.json) | 22 / 3 / 15 | 0.7097 | 32.77 | 2.17 |
| [先校色再提亮](input-results/both/score.json) | 27 / 3 / 10 | 0.8060 | 32.24 | 2.16 |
| [区域平均缩放](input-results/area/score.json) | 27 / 6 / 10 | 0.7714 | 32.06 | 7.59 |

提红降蓝分别对归一到 0–1 的红、蓝通道加减 0.24x(1−x)。90° 命中从 13 降到 7，低弹跳输出从全组三机位共 6 条降到 1 条。Gamma 提亮在 0° 多命中 1 个，在 45° 少命中 1 个。区域平均仅代表这一种抗混叠缩放，不能外推至所有降噪算法。预处理和推理并行，单步耗时变化不会等量反映在整链速度上。

### 第 18 轮，提亮后检测和落点的变化

增加固定 1.30 倍 RGB 增益，上限截到 255。依据是自采亮度 P99 约 166–177，乘 1.30 后接近训练样本的 225。亮部可能饱和。它和 Gamma 0.80 都是整段固定参数，无逐帧自动曝光或基于机位的调参。

合并每机位前 240 帧与紧接的 560 帧，117 个计分落点，比分均含 1 条片尾输出。FPS 用总帧数除以各段总秒数。原图两组预测与第 15 轮逐字节一致。原图与 Gamma 的前 240 帧计时未写球心日志，其他组开启日志。单次计时有波动。

| 输入 | 命中 / 误报 / 漏报 | F1 | 整链 FPS | 最慢片段 FPS | 镜像窗口 / 额外曝光推理次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原图 [720](input-results/raw/score.json) + [1680](input-results/raw-extra/score.json) | 88 / 6 / 29 | 0.8341 | 33.09 | 27.89 | 440 / 84 |
| Gamma [720](input-results/light/score.json) + [1680](input-results/light-extra/score.json) | 90 / 7 / 27 | 0.8411 | 33.63 | 27.81 | 418 / 77 |
| 固定增益 [720](input-results/gain/score.json) + [1680](input-results/gain-extra/score.json) | 92 / 10 / 25 | 0.8402 | 35.22 | 32.27 | 356 / 0 |

统计曝光重试时只数未镜像方向额外推理的次数。固定增益下这两组都未触发重试。球心用相同容差独立匹配，每个球心最多匹配一个人工落点。原图在[前 720 帧复跑](input-results/raw-track/observations.json)和[后 1,680 帧](input-results/raw-extra/observations.json)共覆盖 107/117，固定增益覆盖 114/117。球心靠近人工标注仅说明该时空范围内有观测，无法确认附近轨迹连续、反弹成立或台面过滤正确。

### 第 19 轮，固定参数再验证

按项目[拟定的验证区间](../../experiments/nano_baseline/training_split.json)分别取 0° 的 3461–3880、45° 的 3773–4192、90° 的 3900–4319，避开待确认标注。三段 1,260 帧共 69 个落点，均与上述 2,400 帧无重叠，来自同一场地同三条原片。三组均开启球心日志，均无片尾补发。

| 输入 | 命中 / 误报 / 漏报 | F1 | 整链 FPS | 球心覆盖 |
| --- | --- | ---: | ---: | ---: |
| [原图](input-results/raw-validation/score.json) | 55 / 2 / 14 | 0.8730 | 34.37 | 63/69 |
| [Gamma](input-results/light-validation/score.json) | 56 / 2 / 13 | 0.8819 | 34.37 | 66/69 |
| [固定增益](input-results/gain-validation/score.json) | 58 / 2 / 11 | 0.8992 | 36.47 | 68/69 |

[三组合并统计](input-results/comparison.json) 共有 3,660 帧和 186 个落点。原图 143 / 8 / 43，F1 0.8487，33.52 FPS。Gamma 146 / 9 / 40，F1 0.8563，33.88 FPS。固定增益 150 / 12 / 36，F1 0.8621，35.64 FPS，九段中最慢 32.27 FPS。仅计逐帧循环内写出的事件，三者 F1 依次为 0.8452、0.8529、0.8588。

按机位比较原图与固定增益，0° 命中 31 → 37、误报 5 → 8，45° 命中 53 → 54、误报 1 → 2，90° 命中 59、误报 2，数量相同。固定增益后仍漏报的 36 个落点中有 32 个能在标注附近匹配球心。优先检查这些样本的轨迹连续性、低弹跳和台面过滤。0° 第 4283、4826 帧与 45° 第 5244 帧是需回看的新增误报。

板端目录 `~/board-tests/net-review-84dca69/eagle-color.3DNtFOMd`。可选输入模式见 [input_transform.py](../src/input_transform.py)，省略 `INPUT_TRANSFORM` 默认保留原图。以下命令复现验证回放，将 `online-validation` 换成 `online-nano` 或 `online-extra` 可跑前两组。日志用于文件回放分析，标签仅用于本地评分。

```bash
cd ~/board-tests/net-review-84dca69/eagle-color.3DNtFOMd
for mode in raw light gain; do
    INPUT_TRANSFORM="$mode" SAVE_TRACK=1 VISUAL_REVIEW=1 taskset -c 1-7 bash run_adaptive.sh --maxn online-validation
done
```

在本地实验目录，使用项目的训练包、原片备份和从标注导出的 JSONL 复查统计。

```bash
python ../scripts/measure_inputs.py /path/to/pp_train_data.zip /path/to/input-videos.tar input-results/distribution.json
python ../scripts/score_online.py input-results/gain-validation --gt /path/to/gt.jsonl
python ../scripts/check_observations.py input-results/gain-validation --gt /path/to/gt.jsonl
```

### 第 15–16 轮视觉复核

在固定长度的最近 12 帧缓存上，仅对疑似遮挡和击拍调用 CPU 姿态模型。复核由单独线程执行，按触台帧序发布，最多排队 4 条。先到的困难事件可能拖慢后续事件。台角复核使用已到达的图像与最近的球台框，不取未来帧。

- 公开集 `v000028` 第 35 帧，遮挡后球重新出现。用四次躯干观测核验球从球员身前离开，恢复该落点。另一次遮挡候选首帧即不成立，提前退出省去三次推理。
- `v000106` 第 159 帧，原流程等到第 180 帧才有第二个支持擦边的台面轮廓。在线版用缓存图像补算，第 165 帧发出。
- `v000038` 第 53 帧，剧烈上行伴随手腕靠近，过滤原有误报。

| 轮次 | 整链 FPS | 命中 / 误报 / 漏报 | F1 | 片尾补发 |
| --- | ---: | --- | ---: | ---: |
| [第 11 轮，公开集](online-results/brake-public/score.json) | 31.80 | 90 / 3 / 2 | 0.9730 | 0 |
| [第 15 轮，公开集](online-results/vision-public/score.json) | 31.74 | 92 / 2 / 0 | 0.9892 | 2 |
| [第 16 轮，公开集](online-results/gated-public/score.json) | 31.69 | 92 / 2 / 0 | 0.9892 | 0 |
| [第 15 轮，自采 720 帧](online-results/vision/score.json) | 32.01 | 28 / 3 / 9 | 0.8235 | 1 |
| [第 15 轮，自采 1,680 帧](online-results/vision-extra/score.json) | 33.44 | 60 / 3 / 20 | 0.8392 | 0 |

自采两组合并为 33.00 FPS、F1 0.8341。两组都没有触发新增的姿态或台角复核，预测与第 11 轮逐字节一致。第 16 轮只复测了触发提前退出分支的公开集。第 15–16 轮还将进程限制在 CPU 1–7，不能把相对第 11 轮的所有速度变化都归因于算法。

[第 16 轮每次出点的原始记录](online-results/gated-public/online.jsonl) 中，24 条等待 4 帧、67 条等待 6 帧，另 4 条分别等待 20、22、28、35 帧。第 15 轮统计延迟时排除了片尾补发，不能直接用两轮的 P95 衡量提速。公开集的两次复测均使用同一套权重和输入。

板端新目录 `~/board-tests/net-review-84dca69/eagle-verify.skQhHNhm`。在第 11 轮文件基础上增加 `visual_review.py`。以下命令启用异步复核，省略环境变量仍走原运动判断。

```bash
cd ~/board-tests/net-review-84dca69/eagle-verify.skQhHNhm
VISUAL_REVIEW=1 taskset -c 1-7 bash run_adaptive.sh --maxn online-public
VISUAL_REVIEW=1 taskset -c 1-7 bash run_adaptive.sh --maxn online-nano
VISUAL_REVIEW=1 taskset -c 1-7 bash run_adaptive.sh --maxn online-extra
```

### 在线实验怎么读

新入口沿用 512×288、continuity、补光提前退出。检测线程逐帧投票，CPU 按原帧序消费。在线模式只保留最近 24 个球心、3 次台面观测和 32 帧运动变化，使用已消费的数据做局部判断，复核时不会提前取出检测线程后续的结果。诊断计时、预测列表仍随运行长度增长，当前入口为定长运行。

原轨迹规则要求常规触台至少相隔 6 帧，实拍有连续 4–5 帧一跳的情况。新规则从上一落点起检查 4–6 帧的小弧线，要求轨迹可信、横向同向、台面框支持、两次触台高度接近，且再次触台后球已上升。没有可靠球心时不推算落点。原 720 帧中，90° 命中从 7/18 提高到 13/18，新增的 6 条低弹跳均命中。新增片段没有触发低弹跳规则，尚不能证明它在不同场地下有相同收益。

| 轮次和对照 | 数据 | 命中 / 误报 / 漏报 | F1 | 证据 |
| --- | --- | --- | ---: | --- |
| 7，首版，等 5 帧 | 原 720 帧 | 24 / 4 / 13 | 0.7385 | [在线和片末同跑](online-results/audit/score.json) |
| 8，等 6 帧 | 原 720 帧 | 28 / 3 / 9 | 0.8235 | [30 条在线，1 条片尾](online-results/live/score.json) |
| 8，等 6 帧 | 新增 1,680 帧 | 60 / 2 / 20 | 0.8451 | [同次片末为 56 / 2 / 24](online-results/extra/score.json) |
| 8，等 6 帧 | 官方 2,109 帧 | 82 / 3 / 10 | 0.9266 | [整链 32.10 FPS](online-results/public/score.json) |
| 10，可变等待初版 | 原 720 帧 | 28 / 3 / 9 | 0.8235 | [P95 361 ms](online-results/mixed/score.json) |
| 10，可变等待初版 | 新增 1,680 帧 | 60 / 3 / 20 | 0.8392 | [P95 401 ms](online-results/mixed-extra/score.json) |
| 10，可变等待初版 | 官方 2,109 帧 | 84 / 4 / 8 | 0.9333 | [整链 31.92 FPS](online-results/mixed-public/score.json) |
| 11，当前在线候选 | 原 720 帧 | 28 / 3 / 9 | 0.8235 | [31.97 FPS，中位 233 ms，P95 385 ms](online-results/brake/score.json) |
| 11，当前在线候选 | 新增 1,680 帧 | 60 / 3 / 20 | 0.8392 | [33.03 FPS，中位 222 ms，P95 413 ms](online-results/brake-extra/score.json) |
| 11，当前在线候选 | 官方 2,109 帧 | 90 / 3 / 2 | 0.9730 | [31.80 FPS，中位 234 ms，P95 357 ms](online-results/brake-public/score.json) |

新增片段来自同三条原片的后续 560 帧，范围为 4401–4960、4713–5272、4840–5399，合计 80 个人工点。它和原 720 帧无重叠，机位与场地相同。各轮都使用这些样本做开发回归。读帧至判定从程序读到对应帧开始，包含队列、等待后续帧和计算，不含传感器曝光、驱动缓冲和显示。中位数与 P95 排除片尾补报。回放没有按原速限流，不能当作实打端到端延迟。

### 第 11 轮答辩可引用结论

> 在 Orin NX 16GB 上，球模型保持 512×288。我们用同一套在线规则回放 2,400 帧自采视频。117 个标注落点中，原片末方案命中 77 个，误报 5 个。在线方案命中 88 个，误报 6 个。94 条预测中 93 条在逐帧处理时写出，1 条在片尾补出。官方公开集在线 F1 为 0.9730，整链平均 31.80 FPS。片末方案的 0.9892 需单独标注。

两组自采按帧数除以总耗时合并，在线 32.71 FPS。按总命中、误报和漏报计算，片末 F1 0.7739，在线含片尾补报 0.8341，严格只计结束前已输出的结果为 0.8286。正视机位在两个区间分别为 27.66、28.76 FPS，仍低于 30 FPS。公开集 15 段中有 5 段低于 30 FPS。连续实打的掉帧率、出点延迟、长时间热稳定性仍须单独验收。

### 第 12 轮相机采集复测

RealSense D435i，V4L2 彩色流，按相邻时间戳间隔除以 33.33 ms 四舍五入后估计缺口。三轮识别测试均为 MAXN 固定时钟，无落点，未保存画面。表中帧率按首尾时间戳计算，未计入相机启动。纯抓帧使用 OpenCV 的 `grab()`，不解码、不推理。固定曝光对照沿用原曝光值 166，结束后恢复自动曝光和增益 64。

| 条件 | 处理帧数 | 时间戳 FPS | 超过 1.5 个帧周期的间隔数 | 估计缺口 |
| --- | ---: | ---: | ---: | ---: |
| [720p，预读 1](online-results/camera1/timing.json) | 900 | 29.01 | 6 | 30 |
| [720p，预读 4](online-results/camera4/timing.json) | 900 | 29.01 | 6 | 30 |
| [1080p，预读 1](online-results/camera1080/timing.json) | 900 | 28.46 | 9 | 48 |
| [720p，纯抓帧](online-results/camera-grab.json) | 450 | 29.01 | 3 | 15 |
| [720p，纯抓帧，固定曝光](online-results/camera-fixed.json) | 450 | 28.70 | 4 | 20 |

早期 1,800 帧未发现缺口的结果仅代表当次试跑。此次两组纯抓帧均出现约 200 ms 的间隔，增大缓存和固定曝光都未消除。下一步需要同步记录设备帧序号、硬件时间戳与主机取帧时间，区分源端停顿和主机漏读。板端已恢复 25W 和原时钟。

### 第 13–14 轮采集诊断

只读观察发现，系统盘 NVMe 上游的 PCIe 端口 `0004:00:00.0` 反复记录 AER 非致命错误。该端口和 Tegra xHCI 的中断都由 CPU 0 处理。用 [V4L2 探针](../camera/camera_probe.c) 同时抓取视频与 D4XX 元数据节点的帧号和时间戳，[计数器脚本](../camera/probe_timing.py) 每约 10 ms 读取一次端口计数。各轮 600 帧，4 个采集缓冲，不保存画面。

| 条件 | 帧率 | 内核缺号 | 相机计数器缺号 | PCIe 非致命错误增量 |
| --- | ---: | ---: | ---: | ---: |
| [720p，USB 在 CPU 0](verification-results/concurrent.json) | 28.32 | 31 | 35 | 34 |
| [720p，切到 CPU 2](verification-results/separate.json) | 29.98 | 0 | 0 | 20 |
| [720p，恢复 CPU 0](verification-results/control2.json) | 28.92 | 18 | 22 | 25 |
| [1080p，再切到 CPU 2](verification-results/separate1080.json) | 29.98 | 0 | 0 | 16 |

相机计数器跳号表示交给应用的帧不连续。单靠这组数据无法区分相机、总线与内核各自丢失多少帧。中断分配对照支持共享 CPU 受到干扰的判断。分开后 PCIe 错误仍在发生，不能宣称硬件已修复。未改硬盘设置，也未关闭错误上报。

带完整第 11 轮推理链路复测时，以下各组均将 USB 中断临时放在 CPU 2。帧率按相机时间戳计算，缺口为估计值。未检出落点，不能从中得出实打延迟。测试结束后恢复原中断分配、时钟与 25W 功耗模式。

| 彩色流 | V4L2 缓冲 | 推理 CPU | 帧数 | 时间戳 FPS | 估计缺口 |
| --- | ---: | --- | ---: | ---: | ---: |
| [720p](verification-results/cpu2-720.json) | 2 | 全部 | 900 | 29.95 | 1 |
| [1080p](verification-results/cpu2-1080.json) | 2 | 全部 | 900 | 29.91 | 2 |
| [1080p](verification-results/cpu2-buffer6-1080.json) | 6 | 全部 | 1,800 | 29.95 | 2 |
| [1080p](verification-results/cpu2-away0-1080.json) | 6 | 1–7 | 1,800 | 29.98 | 0 |
| [1080p](verification-results/cpu2-away0-3600.json) | 6 | 1–7 | 3,600 | 29.93 | 6 |

长一轮仍出现 4 次间隔异常，最长 133.4 ms。对外引用时应同时给出两轮结果。原始探针只适用于此板的 D435i 节点组合，在实验目录运行以下命令，输出文件需使用新路径。

```bash
gcc -O2 -Wall -Wextra -Werror camera_probe.c -o camera_probe
taskset -c 4 python3 probe_timing.py --frames 600 --buffers 4 --height 720 sample.json
USB_IRQ_CPU=2 CAMERA_BUFFERS=6 CAMERA_SIZE=1080p FRAMES=3600 taskset -c 1-7 bash run_adaptive.sh --maxn online-camera
```

最后一条命令会临时修改共享 xHCI 中断的 CPU 分配，只适用于核对过控制器与核心编号的这块板。省略 `USB_IRQ_CPU` 会保留原中断设置。原始采集对照只做计时，未写入视频或图像文件。

### 在线复跑与日志

板端目录 `~/board-tests/net-review-84dca69/eagle-live.Ap73elWm`。在原有 benchmark 环境下，新入口需要完整的 [src](../src/) 和[启动脚本](../scripts/run_adaptive.sh)。每次运行会新建结果目录。以下三条回放命令分别复测原片段、后续片段和公开集。

```bash
cd ~/board-tests/net-review-84dca69/eagle-live.Ap73elWm
bash run_adaptive.sh --maxn online-nano
bash run_adaptive.sh --maxn online-extra
bash run_adaptive.sh --maxn online-public
# 相机测试默认 /dev/video4，720p30，900 帧
bash run_adaptive.sh --maxn online-camera
```

`online.jsonl` 每次判定后立即写入并刷新。字段 `frame_id` 为原片触台帧，`emit_frame` 为出点时处理的帧，`tail` 标记片尾补报。`--online only` 的 `predictions.jsonl` 对应同一组预测。`--online audit` 同时执行片末复核，此时 `predictions.jsonl` 保存片末对照，整链耗时含两套判断。用 `python ../scripts/score_online.py 结果目录 --gt 标注文件` 按实际帧范围复算。第 7 轮旧日志无 `tail` 字段且没有片尾补报。第 11 轮为当前入口，之前轮次保留当轮实测文件。

## 512×288 按需镜像复核（2026-12-13）

保留原来的 FP16 球引擎、球台和姿态权重。输入为 1080p，球模型逐帧处理原图。原图中间帧置信度达到 0.75 时，原融合规则直接采用它，可以省去对应的镜像投票。每个窗口覆盖三个时刻，保留相邻窗口，弱帧需要补票时再推理并复用结果。片尾仍处理最后两个时刻。

| 官方公开集 15 段，2,109 帧 | 常规镜像窗口数 | 整链 FPS | 命中 / 误报 / 漏报 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 原双路 | 2,109 | 19.94 | 92 / 2 / 0 | 0.9892 |
| deferred，弱帧补齐所有窗口 | 690 | 27.24 | 92 / 2 / 0 | 0.9892 |
| original，仅保留补光双路 | 0 | 34.26 | 84 / 2 / 8 | 0.9438 |
| balanced，按置信度逐次补算，首次 / 复跑 | 419 | 30.34 / 30.17 | 92 / 2 / 0 | 0.9892 |
| continuity，增加下落轨迹保护 | 478 | 29.66 | 92 / 2 / 0 | 0.9892 |

deferred 的 15 段轨迹和落点与原双路逐字节一致。balanced 只在有候选响应或后续帧有可靠观测时补算，按中间、后一个、前一个窗口的顺序补票，融合置信度达到 0.85 就停止。加上 `--early-retry` 后，补光原图未通过时直接结束本次重试。计入补光，镜像调用从 2,186 降至 424 次。两轮 balanced 轨迹和预测逐字节一致，原双路的 95 条预测帧号均保留，最大偏移 0.94 原图像素。计分时忽略 1 条。两轮各有 6 段低于 30 FPS，最慢约 20 FPS。

### Nano 三机位人工标注抽查

同一批 1080p30 实拍，每个角度 240 帧，起始帧为 4161、4473、4600。按 [原片帧号范围](adaptive-results/nano-scope.json) 和 37 个人工点计分。原双路为 18.97 FPS。balanced 为 28.58 FPS，但正视第 4205 帧后丢失连续轨迹，少命中 1 点。continuity 在三帧持续下落后额外保护两个时刻，允许在原图完全失检时复核。整链为 28.47 FPS，帧循环 33.35 FPS，预测文件与原双路逐字节一致。

| continuity | 整链 FPS | 命中 / 误报 / 漏报 | F1 |
| --- | ---: | ---: | ---: |
| 正视 | 24.88 | 7 / 3 / 4 | 0.6667 |
| 45° | 30.88 | 7 / 0 / 1 | 0.9333 |
| 90° | 30.49 | 7 / 0 / 11 | 0.5600 |
| 总计 | 28.47 | 21 / 3 / 16 | 0.6885 |

这里的 F1 包含连续低弹跳。90° 在 4684–4721 帧有 10 个标注，仅命中 1 个。公开集用于选择补算阈值，自采短片用于调试轨迹保护，二者均属于开发回归。仍需用独立实打回合检查泛化、掉帧和触台至出点延迟。整链含解码、片末复核，不含模型加载。所有本轮性能测试使用 MAXN 固定时钟。

### 在原板复跑

板端实验目录为 `~/board-tests/net-review-84dca69/eagle-adaptive.0cjw0s6a`。脚本依赖上级目录原有的 benchmark、权重、引擎与视频。另行部署请参见[启动说明](../README.md)。省略 `--maxn` 会沿用当前功耗与时钟。原板的常用模式是 25W。

```bash
cd ~/board-tests/net-review-84dca69/eagle-adaptive.0cjw0s6a
bash run_adaptive.sh --maxn public balanced
bash run_adaptive.sh --maxn nano continuity
```

公开集用 `tools/pp_eval.py` 和板端公开真值评分，输入哈希与 [原双路记录](official-public/full-size/inputs.sha256) 相同。自采用 `experiments/nano_baseline/score_nano.py`，传入 `--scope adaptive-results/nano-scope.json`。三段视频哈希匹配原训练切分。人工标注来自 12 月 9 日备份中的 `nano-e2e-r1/kit/人工标注.jsonl`，SHA-256 为 `8d830f40e1632321594368d620be09510adaca699b78c91cdd7456004238e587`。两类评测均按 ±1 帧、50 像素一对一匹配。

[全量计时和评分汇总](adaptive-results/summary.json) · [逐帧轨迹](adaptive-results/tracks.tgz) · [自采预测](adaptive-results/continuity-nano/predictions.jsonl) · [公开集复跑](adaptive-results/repeat/score.json)

## 前期 384×216 实验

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

板上工作目录为 `~/board-tests/net-review-84dca69`。以下命令沿用原版 `eagle_eye_replay.py`，同目录放置 `jetson_ball_runtime.py`。新版 `replay.py` 还需要 `adaptive_views.py`，在独立实验目录中运行。它复用原工作目录的 `benchmark.py`、现场素材和 TensorRT 引擎。输出目录由脚本创建，每轮使用一个新路径。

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
