# 调试、复测与问题定位记录

更新于2026-10-09。本文重点记录调试操作、判定依据和验收过程；算法变化仅作简述。这里的分数均为公开集本地验证，两项独立排名，未提交平台。日志时间采用UTC，换算北京时间需加8小时。

## 1. 第二轮历史证据与核对方法

| 项目 | 当前正式验证 | 检查结果 |
|---|---|---|
| 乒乓球 | `/participant/codex_pp/runs/velocity-CCyhxLS1` | 15视频、2109帧、101行、0非法、0近邻重复警告 |
| 篮球 | `/participant/codex_bb/runs/round2-joint-bxO6dSfp` | 2视频、1500帧、11424行、0非法、0每帧上限警告 |
| 乒乓球成绩 | 精度62.770/75，74.2FPS，速度25，总分87.770 | TP80、FP19、FN12 |
| 篮球严格成绩 | 精度52.537/75，62.0FPS，速度25，总分77.537 | IDF1 0.6481、MOTA 0.7791、TP9776、FP1648、FN520、IDSW106 |
| 篮球旧默认成绩 | 精度53.286/75，总分78.286 | 旧默认评分器漏计257个比赛帧额外预测，以严格口径为主 |

正式代码在 `/participant/pingpang/participant/` 和 `/participant/basketball/participant/`。上述两次运行入口均为 `participant.solution:Solution`，不是候选包入口。`latest_verified_run.txt`、`latest_active_gpu.txt` 是便于查找的指针，不是成绩证据本身；必须继续检查指向目录的状态、预测和评分文件。

仓库中无需连接实例即可查证：

- `experiments/current_verified_result.json`：当前运行、模型和源码SHA256。
- `experiments/round2/evaluations/{pingpang,basketball}/formal/`：正式预测、run_status、run.log和成绩。
- `experiments/round2/basketball/`：阈值校准、逐项诊断、官方环境与方案自检日志。
- `experiments/round2/pingpang/`：独立训练验证、多帧输出对照和部署记录。
- `docs/ARCHIVE_VERIFICATION.json`：受保护文件、正式代码、归档排除检查结果。

初次交接文档曾停在乒乓球83.253、篮球严格51.500，并保留旧分工、“未训练新模型”和早期GPU故障状态。这些是历史结果，不是现在的部署。开发实例上的交接页已改为当前状态及本调试记录的索引，旧文档单独留备份。

## 2. 先检查环境，再启动推理

使用实例已有的指定环境，不依赖登录shell默认的python。以下命令只检查环境，不训练模型。

```bash
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
PY=/opt/conda/envs/conda_env/bin/python3
nvidia-smi
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available()
x = torch.arange(16, device='cuda', dtype=torch.float32)
assert float((x*x).sum().item()) == 1240
torch.cuda.synchronize()
print(torch.__version__, torch.cuda.get_device_name(0))
PY
PYTHONPATH=/participant/pingpang "$PY" /participant/pingpang/scripts/check_env.py
PYTHONPATH=/participant/basketball "$PY" /participant/basketball/scripts/check_env.py
```

本轮官方环境自检确认torch2.1.2+cu118、numpy1.26.4、TensorRT8.6.1、onnxruntime-gpu1.18.1、CUDA执行提供器及ffmpeg CUDA硬件加速；仅可见一张4090，显存报告23GB。详细输出保存在 `experiments/round2/basketball/{basketball,pingpang}_environment_check.log`。

`LD_LIBRARY_PATH`用于让TensorRT、ORT找到指定torch环境内的CUDA/cuDNN库。不能因为一次加载失败就升级torch、numpy、ORT或TensorRT；先区分动态库路径、设备权限和模型兼容问题。训练用额外工具在独立vendor内安装，推理代码不依赖vendor。

### 已发生的GPU异常：有设备文件，却无法初始化

现象是NVML报Unknown Error、CUDA初始化返回100/NO_DEVICE；重启曾短暂恢复，随后再次失败。`/dev/nvidia*`仍存在，因此“文件存在”和“平台显示实例就绪”都不足以证明可以计算。

定位顺序：

1. 核对 `/proc/driver/nvidia/gpus/*/information` 中登记的原获配设备，确认只有一张GPU。
2. 对照 `/proc/self/cgroup` 与 `/proc/self/mountinfo`，确认devices控制器确实属于当前容器作用域。
3. 查看 `/sys/fs/cgroup/devices/devices.list`；故障时没有195号NVIDIA设备规则。
4. 尝试打开原获配设备文件，得到EPERM，说明是设备访问被控制器拒绝，不能归因于模型显存溢出。
5. 在当前容器原作用域中恢复原获配GPU、控制设备及UVM访问规则，再验证NVML可见UUID一致。
6. 最后跑实际CUDA张量分配和平方求和，确认结果1240，并恢复cgroup挂载为只读。

开发恢复脚本为 `/participant/codex_bb/restore_assigned_gpu.sh`。它检查容器作用域、挂载标志、唯一已登记GPU，并只恢复原获配设备；条件不符即停止。该脚本是开发环境辅助，不属于模型、提交补丁或评测推理。已确认的直接原因是设备规则缺失；平台为什么反复丢失规则仍未确认，不能写成已经修好宿主机驱动。

## 3. 一次完整运行究竟要检查什么

每轮使用新输出目录，保留旧预测和旧状态。两个任务的GPU运行串行执行，避免争用导致速度对照失真。

```bash
export PYTHONPATH=/participant:/participant/pingpang
PP_OUT=$(mktemp -d /participant/codex_pp/runs/manual-XXXXXXXX)
"$PY" /participant/pingpang/run.py \
  --input /participant/pingpang/public_data --output "$PP_OUT" \
  --solution participant.solution:Solution --decoder gpu

export PYTHONPATH=/participant:/participant/basketball
BB_OUT=$(mktemp -d /participant/codex_bb/runs/manual-XXXXXXXX)
"$PY" /participant/basketball/run.py \
  --input /participant/basketball/public_data --output "$BB_OUT" \
  --solution participant.solution:Solution --decoder gpu
```

上例展示完整原入口，首次可能需要构建引擎。测速对照时可从相同模型的既有成功运行复制 `trt_cache/` 到新目录，再运行；不要手工把不同权重的engine改名当成同一缓存。正式代码仍从相对 `weights/` 读取ONNX，在评测输出目录编译或加载引擎，不依赖开发目录。

检查 `run_status.json` 时必须核对以下项目：

| 字段或文件 | 判定 | 能发现什么问题 |
|---|---|---|
| 总status | `ok` | 入口是否结束；单看这一项不够 |
| 每个videos条目 | 每条均 `ok`，数量与manifest一致 | 个别视频失败或被超时跳过 |
| 帧数 | 乒乓球总2109；篮球总1500且每条750 | 截断、只跑短片、空解码 |
| validation | `n_errors=0`，检查warnings具体含义 | 越界、非法帧号、重复身份、每帧人数过多 |
| predictions.jsonl | 行数与各视频predictions之和一致 | 输出遗漏或拿了别次运行的预测 |
| solution_info | 原入口、模型后端与实际源码对应 | 候选入口被误当正式部署 |
| run.log和逐视频timing | 检查decoder、cpu_fallback、decode/solution/write耗时 | GPU解码回退或突然变慢 |
| score及源码SHA256 | 与同一个运行和部署记录一致 | 旧成绩配新代码、只覆盖权重没覆盖源码 |

受保护Runner在结束时可能仍写总status=ok，而个别视频条目为failed；因此必须逐条核对。`infer_fps`基于成功帧数和总推理时间，部分失败视频也可能留下一个看似不错的FPS。失败运行、只跑第一条的自检、缓存诊断结果都不作为全量正式成绩。

当前正式运行中乒乓球推理28.4秒，篮球24.2秒；两次都覆盖全部公开视频、无非法行。官方 `check_solution.py`只跑第一条：乒乓球125帧/5点、篮球750帧/7007框均通过，但它是接入检查，不能替代全量验证。

## 4. 速度波动怎么排查，哪些速度不能直接比较

先看框架的 `decode_sec`、`solution_sec`、`write_sec`，再在参赛代码内部拆分分类器、检测器、跟踪和外观编码。GPU利用率低可能意味着CPU预处理或ORT分类占时，不能仅凭“GPU空闲”判断进程没有工作。

早期篮球分类器线程对照，同一测试批的总耗时为：默认6.131秒、1线程6.535秒、2线程3.381秒、4线程1.807秒。选4线程并关闭空闲忙等后，早期同环境完整速度30.5→43.2FPS，精度没有变化。记录见 `experiments/buffered_basketball/classifier_thread_bench.json`，这里的秒数是该批微基准总耗时，不是单帧延迟。

进一步复用固定页主机内存、CUDA输入输出缓冲和预处理画布，早期CPU解码完整速度达到77.3FPS，预测文件与优化前逐字节一致；切换正式GPU解码后达到117.8FPS。CPU解码与GPU解码要分列，不能把切换解码器的收益都算成算法变化。

参赛者自己的 `runtime.py` 使用同一CUDA流执行主机到设备复制、TensorRT异步执行、设备到主机复制，最后同步流。输出numpy视图复用同一缓冲，后续推理会覆盖它，所以多帧投票保存热图时必须 `copy()`；若直接保留视图，三个时间窗口可能变成同一份最新热图。输入形状和float32类型也在调用前检查。

原Runner把prepare与推理时间分开，引擎构建列入总运行时间，但不计入infer_fps。本文FPS都是其正式infer_fps；构建engine本身仍消耗实例时间。加载缓存和重新构建不能混淆，run_status的backend和prepare时间需同时保留。

本轮篮球外观采样间隔5帧→2帧，候选速度71.6→61.4FPS，严格总分77.399→77.537。部署后原入口再次测得62.0FPS及相同预测成绩；小幅速度差按实际运行记录，不改成漂亮的统一数字。速度分50FPS封顶，选择综合分更高的一档。

## 5. 乒乓球：从漏点定位到帧号、热图和事件判据

### 第一步，先分清检测漏球还是事件没触发

公开GT只在评分和诊断中读取。先取某个FN或FP前后短窗口，核对逐帧球坐标、置信度及实际检测帧号；然后再看事件判据。若球已经缺失，先改检测融合；若球轨迹完整但没产生候选，才检查速度变化与抑制条件。训练集标注的是球/球台框，不能自动当作真实触台事件标签。

现有事件判据的有效检查点：置信度至少0.75；前后各2个观测的短窗拟合；观测间缺失间隔最多2帧；投影Y速度下降至少12；强横向反转可能是球拍击球而被排除；相邻事件至少间隔6帧；最终再检查是否明显在球台框外。球台无有效检测时保留原事件，不把整段落点清空。

### 第二步，明确三个输出通道对应哪一帧

设当前送入真实帧号t，输入缓冲为t-2、t-1、t，三个热图通道分别对应这三帧。旧实现取中间通道，球坐标实际属于t-1，不能记录为t。新版本按目标帧聚合：同一帧f分别收集t=f的通道2、t=f+1的通道1、t=f+2的通道0，收齐后再输出f。

因此 `process_frame`不一定立即输出当前帧的点。`VotingBallDetector`在结果内返回实际 `frame_id`，Solution使用该字段；视频结尾剩余两帧在flush中按帧号排序输出。reset同时清除三帧输入、投票缓存、帧计数、轨迹和球台记录，避免跨视频串状态。

坐标解码仍按原模型约定：热图288×512、阈值0.7、权重质心，再分别乘原图W/512和H/288。框架传RGB，不额外按BGR套用归一化。推理预热后第一条视频也要reset，否则帧计数和缓存会包含预热帧。

### 第三步，检测质量与触台分数分别验收

28条按原视频来源隔离的官方训练验证片段，逐帧球中心统计如下：

| 方法 | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| 中间通道 | 2602 | 80 | 263 | 0.93816 |
| 三通道共识坐标 | 2635 | 80 | 230 | 0.94444 |
| 可靠中间坐标优先，仅补缺失 | 2634 | 81 | 231 | 0.94409 |

该验证按球中心距离匹配，且将误差阈值按分辨率缩放；比赛触台评分的50像素固定阈值是另一套指标。不能拿这里0.94444的检测F1去声称落点精度94.44%。

完整公开集里，共识融合虽然补球，却移动了一些原本可靠的坐标，改变接触附近的速度拟合：精度62.033→61.134。最终保留可靠中间坐标，只填缺失或提升一致低置信度观测：TP78→80、FP仍19、FN14→12，精度62.770。缩短横向反转窗口也完整测过，精度60.475，已弃用。没有按公开角度挑选不同后处理。

## 6. 篮球：分层核对检测、场景和身份，避免错归因

### 检测器与跟踪器先各自对照

上一轮在1680官方训练帧、360独立比赛验证帧上微调球员检测器，AP50由0.6118提高到0.9630。跟踪正式验证时仍要重新统计TP/FP/FN/IDSW；检测AP提高不能推出身份分数必然提高。

当前检测阈值0.1；原跟踪设置high_th也为0.1，因而检测输出基本都进入高置信关联，低置信阶段没有形成实际分流。第二轮单独检查改变high阈值、放宽IoU、中心距离补救、外观重连的结果，区分“代码里有两阶段”与“参数下真的使用两阶段”。诊断固定假设都保存在 `hypotheses.json`，没有只保存胜出的一组。

### 场景门控：确认概率含义、分布和开关时机

分类器输出是非比赛概率，值越大越应停止输出球员框。旧0.5阈值会漏掉概率不高但实际是回放的画面。公开回放片段的概率中位数约0.0201，而正常比赛片段中位数约10^-5；这是诊断证据，不能把该片段的帧范围写进推理。

阈值实际在6场独立训练验证比赛的1800帧上校准：0.0023231698时比赛召回0.994965、非比赛召回0.943128；更保守0.0151007222时比赛召回1.0、非比赛召回0.909953。把“训练验证上的单帧召回”与“公开视频上的跟踪分”分开保存。

逐帧概率经过5帧中位数、2帧滞回，检查转场开始和结束是否过早关门、过晚开门。非比赛帧不更新跟踪器，暂存前后的身份状态。当前严格误框2493→1648，但FN448→520，门控付出72个匹配框的损失；IDF1和总分仍提高，不能把它写成所有指标同时变好。

尝试过384×216分类器，官方1680训练帧/360验证帧微调12轮，训练45.36秒。验证集非比赛仅43帧，单图召回变好；放入相同诊断流水线，严格精度50.346/51.028均低于原分类器联合52.399，未部署。断点保存在实例及本地，ONNX和日志入Git；正式weights/clf.onnx仍为上一轮分类器。

### 身份关联：看整段身份一致性，不能只数切换

外观模型在官方训练比赛隔离的7230验证裁剪上校准首尾片段相似度，5556个同人配对、49624个异人配对；平均特征首尾各至少2个观测，1%异人误接受目标给出阈值0.6364196。该配对接受率不等于整段跟踪IDF1。

关联限制为先后不重叠、最多间隔300帧；短间隔位置距离过远不连；两个检索方向都检查歧义；全局一入一出匹配后重映射ID，并断言不存在同帧同ID重复。若断言失败，要检查关联链的时间区间，不能通过静默删除输出把问题掩盖。

原Runner明确支持finish_video返回完整视频预测，并把这部分计算加入solution_sec和infer_sec，因此整段关联不是漏算耗时。当前IDSW仍106，与上一轮相同，但IDTP6254→7038、IDF1 0.5525→0.6481：IDSW没变不代表身份关联没有改善。

### 为什么缓存诊断必须再跑GPU全片

诊断采集只从视频得到检测框、场景概率、外观特征，保存在NPZ；CPU回放用于快速比较关联和门控，GT只供评分。捕获参考方案先复现严格45.986，确认诊断入口没有换掉基线。诊断耗时不包含完整解码与神经网络，不能宣称正式FPS。

胜出组合分别跑5帧与2帧外观采样完整GPU候选，再部署并运行原 `participant.solution:Solution`。当前正式代码不读取这些NPZ，也不读取GT、视频名答案或缓存预测。候选、诊断、正式部署各有独立目录。

## 7. 本地评分的具体核对方式

乒乓球匹配规则是同视频、帧差≤1、欧氏距离≤50像素，一对一分配。valid=false干扰点匹配后忽略；它既不是TP也不是FP。因此当前101条预测中80TP+19FP=99，另外2条被忽略，不能因101不等于99就认定漏写计数。每个角度先汇总TP/FP/FN算F1，再各乘25相加；不是整体F1乘75。

篮球严格口径将所有未匹配预测计FP，包括真正比赛帧上的额外框；旧默认评分器主要计空GT非比赛帧误框。当前严格FP1648、默认1391，相差257；两种口径都保存，主报告严格成绩。IDF1按整段身份匹配，不是对每帧IoU命中率取平均。

重新评分只读取已完成预测，不需要GPU：

```bash
"$PY" /participant/tools/pp_eval.py \
  --pred /participant/codex_pp/runs/velocity-CCyhxLS1/predictions.jsonl \
  --manifest /participant/pingpang/public_data/manifest.json \
  --gt /participant/pingpang/public_data/gt_public.jsonl --json

"$PY" /participant/tools/bb_eval.py \
  --pred /participant/codex_bb/runs/round2-joint-bxO6dSfp/predictions.jsonl \
  --manifest /participant/basketball/public_data/manifest.json \
  --gt /participant/basketball/public_data/gt_public.jsonl --fp-strict --json
```

速度分1至50FPS之间按题目线性公式计算，达到50FPS封顶25；所谓“速度超满分”指FPS有余量，分数本身不会超过25。乒乓球评分脚本部分聚合指标先四舍五入，最终可能在千分位与精确TP/FP/FN计算略有差异；正式记录62.77011367四舍五入为62.770，不以这类末位差异改模型。

## 8. 部署、回退和交付怎么证明没有串版本

先在独立候选包验证，再对照上一次已验证源码和权重哈希。哈希不符时停止覆盖，查明是否有其他进程改代码；不能直接把旧报告视作当前基线。

部署顺序为权重、配置、辅助模块在前，solution入口最后原子替换。每次覆盖前留完整备份，正式入口复测成功后才更新“当前”指针；跑候选时临时更新的乒乓球指针会恢复，避免候选分数被误认成正式成绩。

| 回退内容 | 开发实例路径 |
|---|---|
| 第二轮前乒乓球87.033 | `/participant/codex_pp/backup/before_gap_fill_20261009` |
| 第二轮前篮球严格70.986 | `/participant/codex_bb/backup/before_sequence_tracking_20261009` |
| 篮球5帧外观采样77.399 | `/participant/codex_bb/backup/before_dense_sequence_20261009` |

本轮两项integrity均通过，仓库受保护文件再次逐字节对照原工程包。官方环境与方案自检日志留存。交付补丁为 `contest_participants_round2_20261009.zip`，31,001,395字节，SHA256：

```text
d4e48803e0b0bc135493a6c8610bfa114da89414fd05a434a9bea99a989f4b8e
```

ZIP仅含两任务内层参赛者代码、ONNX、配置及清单，共27个推理文件。每个成员哈希与远端、下载副本及仓库当前参赛代码一致；不包含数据、GT、训练vendor、engine缓存、设备修复脚本或聊天原文。它是代码权重补丁，不是Docker镜像，不是已经完成的平台提交。

### 仍未解决的调试边界

公开篮球只有同一场比赛的两个片段，不能据此保证隐藏比赛达到77.537。当前仍有回放误检及长时间身份错误；需要官方训练集连续片段覆盖更多回放类型并按比赛隔离验证。乒乓球剩余12个漏点、19个误报中0度和45度仍占主要部分，接触事件训练需要在官方训练视频上另外确认标签。设备权限丢失的触发原因也仍未定位到平台侧。

下一轮先做这些数据与错误准备，确定能在独立验证集检验的问题，再占卡训练；按完整精度加速度分取舍，保留失败对照和回退版本。

## 第三轮：计算余量换精度

第三轮正式入口乒乓球89.662、50.1FPS，篮球严格80.240、59.0FPS。具体参数校准、失败的逐帧外观版本、场景和球热图翻转时间对齐见history/13、14，逐层日志及完整预测见experiments/round3。此前章节是第二轮历史结果。两项保护框架、环境和官方方案自检继续通过；补丁包contest_participants_round3_20261009.zip共29个推理文件、31,003,733字节，SHA256 cff120c348c73564f4768e746a34315ec7c96b21df3d97eff3854938a2a54095。

篮球逐帧外观精度53.272但48.0FPS，速度24.020分使总分77.292低于第二轮77.537，故未采用；每2帧关联加场景翻转复核达到80.240。乒乓球增加4个正确落点和1个误报达到89.662。测速会波动，保留同版本51.7与59.0的篮球完整运行及47.4的官方单视频自检，不把短片速度误当整个任务速度。

## 第四轮当前结果与精度优先实验

当前正式篮球83.337/53.3FPS、乒乓球沿用89.662/50.1FPS。当前依据experiments/current_verified_result.json和experiments/round4，前面的第二/三轮数字是当时对照。新模型CPU同样预测但速度27.8，联合模型39.3且精度下降，均弃用。乒乓球ROI在源隔离验证检测稍好，公开触台更差、28.8FPS，弃用。训练和校准来源隔离，记录与最佳/末轮完整断点有哈希备份。正式篮球重新跑2视频1500帧，两项官方环境、方案与框架校验通过；乒乓球复用原完整正式证据。详细参数、完整预测和错误计数见history/15、16。GPU权限恢复只发生在开发环境，不加入正式方案。

## 第五轮最终锁定与重复完整验收

比较5个篮球、3个乒乓球完整候选，选定方案两项各复测两次；预测逐字节一致，速度采用较慢一轮。篮球严格84.693/52.1FPS，乒乓球89.662/55.0FPS。最终以docs/FINAL_RESULT.md和experiments/current_verified_result.json为准，前面各轮为当时历史。校准指标变量覆盖的初次诊断已修正并重跑，阈值和权重不受影响；所有原始诊断与修正证据保留。正式包排除原未使用FP32身份权重，旧权重在历史及回退备份。官方环境、方案与框架完整性均通过，候选与重复评测见experiments/round5。

## 第六轮结构改动与对照

2个篮球、4个乒乓球完整候选，采用有效比赛时间身份重连与噪声容差连续飞行约束。正式入口各两次、预测逐字节一致，较慢运行篮球86.391/54.5FPS，乒乓球91.285/55.0FPS。原始捕获数组序列化失败、候选元数据访问失败均已修复并留日志。所有失败不计成绩；源验证与公开完整指标不同口径已区分。所有证据和当前补丁包哈希见FINAL_RESULT.md及experiments/round6。

## 第七轮最终对照与验收

5个完整候选、3个离线未通过结构方案。采用稳健整段外观与四点飞行补救；两项各复测两次，预测逐字节一致，较慢运行篮球88.715/49.8FPS、乒乓球91.380/53.7FPS。乒乓球仅增0.095，原始取舍明确保留；篮球源验证和公开完整身份指标同时改善。官方环境、方案、框架和正式推理哈希通过，最终清单见FINAL_RESULT.md及experiments/round7。
