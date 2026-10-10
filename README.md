# 多视角乒乓球落点检测与篮球球员跟踪

利用视频中的短时运动变化识别乒乓球触台落点，并通过球员检测、场景门控与轨迹关联完成篮球跟踪。两项分别排名，精度75分、速度25分。

## 当前公开集本地验证

| 任务 | 精度 /75 | FPS | 总分 /100 |
|---|---:|---:|---:|
| 乒乓球落点 | 66.380 | 59.4 | 91.380 |
| 篮球跟踪，严格计入全部误检 | 63.813 | 61.9 | 88.813 |

当前第八轮为同题双卡执行：乒乓球原图与翻转图并行，篮球检测与前一帧外观并行。权重、阈值和精度沿用第七轮；正式入口各复测两次，预测一致，按较慢一次报告。两项独立排名，以上为公开集本地估算，未提交平台。完整对照与交付见[最终结果](docs/FINAL_RESULT.md)。

## 思路

乒乓球将原图与水平翻转图的三帧热图按实际帧号对齐，保留可靠原坐标、只补弱检测，再用短窗口速度变化与球台过滤识别落点。再在近邻抑制前检查两侧连续运动；阈值由官方训练留出球中心轨迹校准。短窗失败时再以四点飞行曲线补救。当前正确81、误报9、漏报11，本轮仅小幅收益。

篮球用原图与水平翻转图复核场景，每两帧提取外观，逐帧结合位置与外观代价匹配，再做整段身份重连；融合权重和阈值由独立训练比赛校准。高清重裁图微调ResNet18身份模型，用CUDA执行；采用FP16卷积、FP32特征归一化与独立训练验证集校准的99%比赛召回门控；整段身份重连使用有效比赛时钟，排除回放的暂停时间；用整段一致外观降低遮挡干扰；当前严格IDF1为0.8706，全部误框1151、漏框530、局部身份切换160。

## 调试记录

调试过程直接记录在本README。当前结果是第八轮；先列双卡验收、最终结构对照及重复复测，再保留前六轮的问题定位、日志依据与复现操作。算法改进简述见上面的“思路”，各阶段实现快照见 `history/`。

### 双卡复测与效果视频：准备与测速核对

两张卡共同执行同一道题。乒乓球将同一球模型的原图热图放在GPU0、水平翻转热图放在GPU1，同时运行后按实际帧号融合；篮球将球员检测放在GPU0、外观模型放在GPU1，检测下一帧时计算上一帧外观，并在视频结束前收齐全部任务。模型、阈值和身份关联方法沿用第七轮。

新实例首先检查两张4090的实际CUDA计算，各执行`arange(16).square().sum()`，均返回1240；GPU设备可枚举不等于设备始终可用。安装期间再次出现NVML初始化失败、torch显示0卡，重启后恢复。两项原check_env和integrity通过；完整验收后已更新正式参赛代码和当前清单，候选与准备快照存于`experiments/round8_dual_gpu_preparation/`，8次完整运行证据存于`experiments/round8/`。

迁移原工程时发现ZIP部分中文文件名含UTF-8字节却没有UTF-8标志。直接extractall会形成错误路径甚至超过文件名长度；读取ZIP信息时先将cp437解码结果恢复成字节，再尝试UTF-8/GBK，最后逐条检查manifest视频路径。官方数据仅用于解码与评分，候选不读取GT。传输文件均检查SHA256，第七轮交付包哈希仍为上文清单记录。

空实例缺少TRT、ORT、媒体与科学计算库。普通pip单流下载仅约100KB/s；改用HTTP Range并发获取官方发布包，校验PyPI SHA256和ZIP CRC后离线安装。NVIDIA TensorRT库约825MB，远端并发下载20.5秒，本机独立下载的SHA256同为`b8445cdba68d108345c95a65167c2bb6e03cb3e6cd6cb51e86f1028151d5a93e`。安装TRT源码封装时离线构建隔离缺setuptools，使用现有构建环境；封装会自行调用pip安装依赖，因此通过环境继承禁止重新解析基础库。该8.6.1发布包的插件实际需要`libcublas.so.12`，另装12.1.3.1侧库，并将其路径接在torch/lib之后；torch2.1.2+cu118、numpy1.26.4、ORT1.18.1与TRT8.6.1均经原check_env验证。设备丢失和动态库缺失分别检查，不能因后者报错就认定GPU坏了。

PowerShell写回shell文件时也出现CRLF导致`set -euo pipefail`解析失败；重新按LF字节写入并原子上传。每轮独立输出目录与显存/利用率记录，首次编译TensorRT缓存，后续候选复用同一基线缓存；核对15视频2109帧和2视频1500帧、非法预测0、CPU解码回退0，再比较精度、总耗时及预测哈希。

效果视频从预测JSONL与原视频绘制，黄色圈标出触台事件，篮球彩色框及ID显示球员身份。ID不是球衣号码。原始时长保留，统一H.264播放格式；视频不使用GT生成标记。已验证第七轮日志只有片段均值，展示版明确标注“平均”；双卡复测增加最近1秒逐帧处理吞吐，计时包装器放在候选模块，框架不改。动态值覆盖解码及逐帧处理，整体FPS还计入finish_video融合/关联，二者分开显示。视频与原始数据不入Git，生成器见`analysis/render_prediction_videos.py`。


同机基线/双卡候选：乒乓球47.3→59.6 FPS，篮球59.9→60.6 FPS，两题预测SHA256分别一致。篮球差值小，不能据此断言稳定提速。正式双卡复测乒乓球59.4/65.2 FPS、篮球61.9/62.7 FPS，代表值取较慢者；4轮正式入口都覆盖全片且预测一致，两卡利用率记录确认实际执行，峰值显存低于每卡24GB。六个ONNX及全部算法阈值保持不变。新实例重建引擎的浮点坐标与旧实例字节哈希不同，当前完整精度仍相同；本轮逐字节一致的结论指同机对照与重复运行。

用户提供的单卡覆盖包24个文件均与第七轮吻合；双卡覆盖包26个文件，修改3个、新增2个，共享ONNX逐字节一致。覆盖包SHA256 `c9691647e65cf316779a759743a09ad531c6d932707b563bdeeb96be83e71966`。完整38文件补丁SHA256 `cf308c1a2c79813f0c58c00109bf421842a8e83e988316a8d05514329799d5b5`；部署前完整备份位于`/participant/dual_eval/backup_round7_before_dual`。

### 第七轮历史：稳健整段身份与飞行曲线补救

篮球独立训练留出关联身份率86.09%→87.50%，公开完整IDF1 0.8169→0.8706，主要提升来自跨段身份持续，检测框不变。乒乓球补回1个真落点、也新增1个误点，精度增0.095，是小收益。首尾局部稳健、五点补救、放宽反向以及强制长曲线都未胜出，证据保留。

正式两次篮球58.0FPS、49.8FPS、乒乓球54.9FPS、53.7FPS，预测逐字节一致，最终按较慢一轮报告；完整覆盖2视频1500帧和15视频2109帧。官方环境、方案和框架检查通过。当前补丁包`contest_participants_round7_20261009.zip`，36个推理文件、51,687,571字节，SHA256 `e956676d289962b1f04d1a01cf46ed659a54147e6ed3b3f207df2b5360c8b87c`。当前以docs/FINAL_RESULT.md、experiments/current_verified_result.json为准；以下保持历史记录，旧交付及哈希均保留。

### 第六轮历史：回放身份时钟与连续飞行约束

两项沿用模型权重，改事件和整段关联结构。篮球回放时暂停关联计时，真实长回放后仍可连接同一球员；乒乓球用官方训练留出运动几何校准两侧连续性，抑制静止假点与跳点造成的假落台。比较2个篮球、4个乒乓球候选，见history/19_scene_aware_identity_clock.md、history/20_continuous_flight_contact.md。

篮球时钟的源验证稀疏干净框身份率86.19%→86.09%，略降，公开集完整IDF1改善；重置虽在该近似源验证更好，公开集反而较差，未采用。乒乓球少12个误点，也少4个正确点；以综合分选择。两次正式测速篮球56.8FPS、54.5FPS、乒乓球55.1FPS、55.0FPS，逐字节预测一致。官方环境、方案、框架完整性均通过，两个诊断接入失败的原始日志与修复记录保留。

正式代表目录：篮球`/participant/codex_bb/runs/round6-ekbYNMjc`，乒乓球`/participant/codex_pp/runs/velocity-Y1ctUrO0`。当前补丁包`contest_participants_round6_20261009.zip`，34个推理文件，51,683,588字节，SHA256 `43e06c99fb72ee402fc2193658e4c4e9e340ec9eacb5c7b44441731afafb9adb`。完整证据在experiments/round6；以下保持当时历史记录，当前结果以部署清单和docs/FINAL_RESULT.md为准。

### 第五轮历史：8个候选与两次正式复测

篮球选择半精度身份模型、每2帧外观与更严格场景门控；逐帧外观、身份翻转复核、继续收紧场景门控均未胜出。乒乓球算术热图、几何热图和训练留出集校准阈值的热图合并均未胜出，保留原点投票。完整对照、源隔离校准和失败原因见 `history/17_half_identity_and_scene_gate.md`、`history/18_heat_fusion_and_final_repetition.md`。

两项正式入口各做两次完整复测，篮球52.1FPS、58.0FPS、乒乓球55.0FPS、55.3FPS；重复预测SHA256一致。最终按较慢一轮报告，篮球84.693、乒乓球89.662。正式代表目录：篮球`/participant/codex_bb/runs/round5-3SEYz0To`、乒乓球`/participant/codex_pp/runs/velocity-92CkmfJD`。两项输出均0非法，官方环境、方案、保护框架及源码/模型哈希检查通过。

最终交付 `contest_participants_round5_20261009.zip`，31个推理文件、51,679,541字节，SHA256 `91044471eeedba29f03df8c7c25653c0577dd9897f680302e32ad3fb1e87e514`。当前以 `experiments/current_verified_result.json` 和 `docs/FINAL_RESULT.md` 为准；下面保留当时的历史证据。

### 第四轮历史：更强身份模型换精度

篮球正式全量运行 `/participant/codex_bb/runs/round4-aOH3pSoL`，2视频1500帧，11430行、0非法，28.1秒/53.3FPS，严格精度58.337、总分83.337。训练验证检索率87.24%→93.42%；完整比赛IDF1 0.7057→0.7757，严格MOTA 0.7811。12轮训练约96秒，训练与验证比赛隔离，权重及关联阈值均由训练留出比赛校准。

大模型CPU27.8FPS虽然同样精度，总分仅72.464；新旧特征联合39.3FPS、总分77.681，均弃用。乒乓球加球台ROI的球检测F1微升，但完整触台TP83/FP23/FN9、28.8FPS，总分77.674，保留上一轮89.662。没有为某条公开视频单独定参数。官方自检、保护框架检查及原框架完整预测校验通过，详见 `history/15_high_resolution_player_identity.md`、`history/16_table_roi_completion_rejected.md` 和 `experiments/round4/`。

当前交付包 `contest_participants_round4_20261009.zip` 共31个推理文件、72,517,209字节，SHA256：

```text
a8d58076f9f2fadaba2f3b3cbd0eee6a2dfd2290ec7e191c611e3a296d228a12
```

第三轮校准报告把采样间隔误写15帧，核对原样本实际为10帧；修正文档，保留原始报告与真实指标。第四轮从帧号计算间隔。当前正式成绩和源码清单以 `experiments/current_verified_result.json` 为准；以下均是当时历史证据。

### 第三轮历史：先核对完整结果，再比较综合分

| 核对项 | 乒乓球 | 篮球 |
|---|---|---|
| 正式运行目录 | `/participant/codex_pp/runs/velocity-LxMgkiPm` | `/participant/codex_bb/runs/round3-QezwwO55` |
| 完整覆盖 | 15视频、2109帧 | 2视频、1500帧 |
| 输出与校验 | 106行、0非法、0近邻重复警告 | 11425行、0非法、0每帧上限警告 |
| 正式计速 | 50.1FPS，速度25分 | 59.0FPS，速度25分 |
| 精度与错误 | TP84、FP20、FN8 | TP9815、FP1610、FN481、IDSW145 |

正式运行用 `participant.solution:Solution`，包含逐帧推理、末尾融合和整段关联计算；检查每条视频成功、完整帧数及输出校验后才评分。两项框架完整性、官方环境与方案自检通过，运行、预测及源码哈希见 `experiments/current_verified_result.json` 和 `experiments/round3/`。

篮球先比较每帧与每2帧外观提取：每帧版本精度53.272，48.0FPS使速度只得24.020，综合77.292低于第二轮77.537，弃用。每2帧版本精度54.832、62.2FPS，总分79.832，再做场景翻转复核得到80.240。判定依据是完整精度加速度分，不能只看精度上涨。当前IDSW145高于第二轮106，但IDF1从0.6481提高到0.7057，说明局部切换数与整段身份一致性需要分别核对。严格FP1610比旧默认1352多258个比赛帧额外框，主报告严格80.240，旧默认80.992另存。

乒乓球先在28条按原来源隔离的官方训练验证视频核对翻转热图的逆变换和真实帧号：球中心F1从0.94409到0.95236，TP2634→2689、FP81→93、FN231→176。逐帧检测指标改善后，再跑15条公开片段检查触台事件，TP80→84、FP19→20、FN12→8。公开GT只用于后者评分与诊断，未用于训练。算法保持事件判据、球台过滤不变，避免将检测F1直接当作触台比赛分数。

测速有实测波动：篮球同方案完整候选51.7FPS、正式59.0FPS，官方单视频自检47.4FPS；乒乓球完整候选56.1FPS、正式50.1FPS，官方短片自检52.3FPS。自检只跑第一条，不能拿47.4当全任务成绩，也不能拿56.1替换正式50.1。乒乓球正式速度接近50分界，后续修改需重新测完整任务并计算实际速度扣分。

原图和翻转图均使用同一权重。球热图逆变换后按原始目标帧号归并，可靠原坐标仍保留，末尾缓存冲刷计入时间；场景概率原图与翻转图取平均，在1800帧独立训练比赛验证集上重校阈值0.0030323621，再进行平滑与滞回。详细参数和失败对照见 `history/13_online_identity_and_scene_ensemble.md`、`history/14_reflected_ball_completion.md`，不按公开视频分别挑选参数。

当前交付包 `contest_participants_round3_20261009.zip` 共29个推理文件、31,003,733字节，SHA256：

```text
cff120c348c73564f4768e746a34315ec7c96b21df3d97eff3854938a2a54095
```

### 前两轮问题定位与复现细节

以下保留第二轮当时的完整证据和具体操作，数值是历史对照；当前成绩、运行及交付以上表和当前清单为准。通用的环境检查、耗时拆分、帧号排查、评分与部署核对继续适用。日志采用UTC，换算北京时间需加8小时。

### 1. 第二轮的运行证据与验收
| 项目 | 第二轮正式验证 | 检查结果 |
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

### 2. 先检查环境，再启动推理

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

#### 已发生的GPU异常：有设备文件，却无法初始化

现象是NVML报Unknown Error、CUDA初始化返回100/NO_DEVICE；重启曾短暂恢复，随后再次失败。`/dev/nvidia*`仍存在，因此“文件存在”和“平台显示实例就绪”都不足以证明可以计算。

定位顺序：

1. 核对 `/proc/driver/nvidia/gpus/*/information` 中登记的原获配设备，确认只有一张GPU。
2. 对照 `/proc/self/cgroup` 与 `/proc/self/mountinfo`，确认devices控制器确实属于当前容器作用域。
3. 查看 `/sys/fs/cgroup/devices/devices.list`；故障时没有195号NVIDIA设备规则。
4. 尝试打开原获配设备文件，得到EPERM，说明是设备访问被控制器拒绝，不能归因于模型显存溢出。
5. 在当前容器原作用域中恢复原获配GPU、控制设备及UVM访问规则，再验证NVML可见UUID一致。
6. 最后跑实际CUDA张量分配和平方求和，确认结果1240，并恢复cgroup挂载为只读。

开发恢复脚本为 `/participant/codex_bb/restore_assigned_gpu.sh`。它检查容器作用域、挂载标志、唯一已登记GPU，并只恢复原获配设备；条件不符即停止。该脚本是开发环境辅助，不属于模型、提交补丁或评测推理。已确认的直接原因是设备规则缺失；平台为什么反复丢失规则仍未确认，不能写成已经修好宿主机驱动。

### 3. 一次完整运行究竟要检查什么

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

第二轮正式运行中乒乓球推理28.4秒，篮球24.2秒；两次都覆盖全部公开视频、无非法行。官方 `check_solution.py`只跑第一条：乒乓球125帧/5点、篮球750帧/7007框均通过，但它是接入检查，不能替代全量验证。

### 4. 速度波动怎么排查，哪些速度不能直接比较

先看框架的 `decode_sec`、`solution_sec`、`write_sec`，再在参赛代码内部拆分分类器、检测器、跟踪和外观编码。GPU利用率低可能意味着CPU预处理或ORT分类占时，不能仅凭“GPU空闲”判断进程没有工作。

早期篮球分类器线程对照，同一测试批的总耗时为：默认6.131秒、1线程6.535秒、2线程3.381秒、4线程1.807秒。选4线程并关闭空闲忙等后，早期同环境完整速度30.5→43.2FPS，精度没有变化。记录见 `experiments/buffered_basketball/classifier_thread_bench.json`，这里的秒数是该批微基准总耗时，不是单帧延迟。

进一步复用固定页主机内存、CUDA输入输出缓冲和预处理画布，早期CPU解码完整速度达到77.3FPS，预测文件与优化前逐字节一致；切换正式GPU解码后达到117.8FPS。CPU解码与GPU解码要分列，不能把切换解码器的收益都算成算法变化。

参赛者自己的 `runtime.py` 使用同一CUDA流执行主机到设备复制、TensorRT异步执行、设备到主机复制，最后同步流。输出numpy视图复用同一缓冲，后续推理会覆盖它，所以多帧投票保存热图时必须 `copy()`；若直接保留视图，三个时间窗口可能变成同一份最新热图。输入形状和float32类型也在调用前检查。

原Runner把prepare与推理时间分开，引擎构建列入总运行时间，但不计入infer_fps。本文FPS都是其正式infer_fps；构建engine本身仍消耗实例时间。加载缓存和重新构建不能混淆，run_status的backend和prepare时间需同时保留。

本轮篮球外观采样间隔5帧→2帧，候选速度71.6→61.4FPS，严格总分77.399→77.537。部署后原入口再次测得62.0FPS及相同预测成绩；小幅速度差按实际运行记录，不改成漂亮的统一数字。速度分50FPS封顶，选择综合分更高的一档。

### 5. 乒乓球：从漏点定位到帧号、热图和事件判据

#### 第一步，先分清检测漏球还是事件没触发

公开GT只在评分和诊断中读取。先取某个FN或FP前后短窗口，核对逐帧球坐标、置信度及实际检测帧号；然后再看事件判据。若球已经缺失，先改检测融合；若球轨迹完整但没产生候选，才检查速度变化与抑制条件。训练集标注的是球/球台框，不能自动当作真实触台事件标签。

现有事件判据的有效检查点：置信度至少0.75；前后各2个观测的短窗拟合；观测间缺失间隔最多2帧；投影Y速度下降至少12；强横向反转可能是球拍击球而被排除；相邻事件至少间隔6帧；最终再检查是否明显在球台框外。球台无有效检测时保留原事件，不把整段落点清空。

#### 第二步，明确三个输出通道对应哪一帧

设当前送入真实帧号t，输入缓冲为t-2、t-1、t，三个热图通道分别对应这三帧。旧实现取中间通道，球坐标实际属于t-1，不能记录为t。新版本按目标帧聚合：同一帧f分别收集t=f的通道2、t=f+1的通道1、t=f+2的通道0，收齐后再输出f。

因此 `process_frame`不一定立即输出当前帧的点。`VotingBallDetector`在结果内返回实际 `frame_id`，Solution使用该字段；视频结尾剩余两帧在flush中按帧号排序输出。reset同时清除三帧输入、投票缓存、帧计数、轨迹和球台记录，避免跨视频串状态。

坐标解码仍按原模型约定：热图288×512、阈值0.7、权重质心，再分别乘原图W/512和H/288。框架传RGB，不额外按BGR套用归一化。推理预热后第一条视频也要reset，否则帧计数和缓存会包含预热帧。

#### 第三步，检测质量与触台分数分别验收

28条按原视频来源隔离的官方训练验证片段，逐帧球中心统计如下：

| 方法 | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| 中间通道 | 2602 | 80 | 263 | 0.93816 |
| 三通道共识坐标 | 2635 | 80 | 230 | 0.94444 |
| 可靠中间坐标优先，仅补缺失 | 2634 | 81 | 231 | 0.94409 |

该验证按球中心距离匹配，且将误差阈值按分辨率缩放；比赛触台评分的50像素固定阈值是另一套指标。不能拿这里0.94444的检测F1去声称落点精度94.44%。

完整公开集里，共识融合虽然补球，却移动了一些原本可靠的坐标，改变接触附近的速度拟合：精度62.033→61.134。最终保留可靠中间坐标，只填缺失或提升一致低置信度观测：TP78→80、FP仍19、FN14→12，精度62.770。缩短横向反转窗口也完整测过，精度60.475，已弃用。没有按公开角度挑选不同后处理。

### 6. 篮球：分层核对检测、场景和身份，避免错归因

#### 检测器与跟踪器先各自对照

上一轮在1680官方训练帧、360独立比赛验证帧上微调球员检测器，AP50由0.6118提高到0.9630。跟踪正式验证时仍要重新统计TP/FP/FN/IDSW；检测AP提高不能推出身份分数必然提高。

当前检测阈值0.1；原跟踪设置high_th也为0.1，因而检测输出基本都进入高置信关联，低置信阶段没有形成实际分流。第二轮单独检查改变high阈值、放宽IoU、中心距离补救、外观重连的结果，区分“代码里有两阶段”与“参数下真的使用两阶段”。诊断固定假设都保存在 `hypotheses.json`，没有只保存胜出的一组。

#### 场景门控：确认概率含义、分布和开关时机

分类器输出是非比赛概率，值越大越应停止输出球员框。旧0.5阈值会漏掉概率不高但实际是回放的画面。公开回放片段的概率中位数约0.0201，而正常比赛片段中位数约10^-5；这是诊断证据，不能把该片段的帧范围写进推理。

阈值实际在6场独立训练验证比赛的1800帧上校准：0.0023231698时比赛召回0.994965、非比赛召回0.943128；更保守0.0151007222时比赛召回1.0、非比赛召回0.909953。把“训练验证上的单帧召回”与“公开视频上的跟踪分”分开保存。

逐帧概率经过5帧中位数、2帧滞回，检查转场开始和结束是否过早关门、过晚开门。非比赛帧不更新跟踪器，暂存前后的身份状态。第二轮严格误框2493→1648，但FN448→520，门控付出72个匹配框的损失；IDF1和总分仍提高，不能把它写成所有指标同时变好。

尝试过384×216分类器，官方1680训练帧/360验证帧微调12轮，训练45.36秒。验证集非比赛仅43帧，单图召回变好；放入相同诊断流水线，严格精度50.346/51.028均低于原分类器联合52.399，未部署。断点保存在实例及本地，ONNX和日志入Git；正式weights/clf.onnx仍为上一轮分类器。

#### 身份关联：看整段身份一致性，不能只数切换

外观模型在官方训练比赛隔离的7230验证裁剪上校准首尾片段相似度，5556个同人配对、49624个异人配对；平均特征首尾各至少2个观测，1%异人误接受目标给出阈值0.6364196。该配对接受率不等于整段跟踪IDF1。

关联限制为先后不重叠、最多间隔300帧；短间隔位置距离过远不连；两个检索方向都检查歧义；全局一入一出匹配后重映射ID，并断言不存在同帧同ID重复。若断言失败，要检查关联链的时间区间，不能通过静默删除输出把问题掩盖。

原Runner明确支持finish_video返回完整视频预测，并把这部分计算加入solution_sec和infer_sec，因此整段关联不是漏算耗时。第二轮IDSW仍106，与上一轮相同，但IDTP6254→7038、IDF1 0.5525→0.6481：IDSW没变不代表身份关联没有改善。

#### 为什么缓存诊断必须再跑GPU全片

诊断采集只从视频得到检测框、场景概率、外观特征，保存在NPZ；CPU回放用于快速比较关联和门控，GT只供评分。捕获参考方案先复现严格45.986，确认诊断入口没有换掉基线。诊断耗时不包含完整解码与神经网络，不能宣称正式FPS。

胜出组合分别跑5帧与2帧外观采样完整GPU候选，再部署并运行原 `participant.solution:Solution`。第二轮正式代码不读取这些NPZ，也不读取GT、视频名答案或缓存预测。候选、诊断、正式部署各有独立目录。

### 7. 本地评分的具体核对方式

乒乓球匹配规则是同视频、帧差≤1、欧氏距离≤50像素，一对一分配。valid=false干扰点匹配后忽略；它既不是TP也不是FP。因此第二轮101条预测中80TP+19FP=99，另外2条被忽略，不能因101不等于99就认定漏写计数。每个角度先汇总TP/FP/FN算F1，再各乘25相加；不是整体F1乘75。

篮球严格口径将所有未匹配预测计FP，包括真正比赛帧上的额外框；旧默认评分器主要计空GT非比赛帧误框。第二轮严格FP1648、默认1391，相差257；两种口径都保存，主报告严格成绩。IDF1按整段身份匹配，不是对每帧IoU命中率取平均。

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

### 8. 部署、回退和交付怎么证明没有串版本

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

ZIP仅含两任务内层参赛者代码、ONNX、配置及清单，共27个推理文件。每个成员哈希与远端、下载副本及该阶段仓库参赛代码一致；不包含数据、GT、训练vendor、engine缓存、设备修复脚本或聊天原文。它是代码权重补丁，不是Docker镜像，不是已经完成的平台提交。

#### 仍未解决的调试边界

公开篮球只有同一场比赛的两个片段，不能据此保证隐藏比赛达到77.537。仍有回放误检及长时间身份错误；需要官方训练集连续片段覆盖更多回放类型并按比赛隔离验证。第二轮乒乓球剩余12个漏点、19个误报中0度和45度仍占主要部分，接触事件训练需要在官方训练视频上另外确认标签。设备权限丢失的触发原因也仍未定位到平台侧。

下一轮先做这些数据与错误准备，确定能在独立验证集检验的问题，再占卡训练；按完整精度加速度分取舍，保留失败对照和回退版本。

## 目录

- `participant/`：原始受保护框架及当前正式参赛者代码、ONNX权重、配置。
- `tools/`：本地评分、早期训练与评测工具，不能作为推理答案来源。
- `analysis/`：误差诊断、数据划分、训练、推理优化及复测脚本。
- `experiments/`：采用和未采用的代码快照、训练日志、模型、完整运行与评分证据。
- `history/`：按方法整理的阶段记录、文件修改及来源摘要。
- `docs/`：题目约束、复现说明和当前方案记录。

## 复现

使用指定 `pytorch 2.1.2-ubuntu22.04-p3.10-cuda11.8` 或官方基础镜像，将仓库中的 `participant/` 放到容器 `/participant`，将 `tools/` 放到 `/participant/tools`。从官网下载官方数据，将公开集恢复到两任务的 `public_data/`，训练集在参赛代码区外解压。不得覆盖基础组件。

```bash
cd /participant
python3 pingpang/integrity.py --verify
python3 basketball/integrity.py --verify
mkdir -p input
ln -s ../pingpang/public_data input/pingpang
ln -s ../basketball/public_data input/basketball
./run_all.sh input output
```

第一次运行会从ONNX编译TensorRT引擎，开发复测可复用缓存；50FPS以上速度满分。环境和方案自检详见 `docs/REPRODUCE.md`。权重与正式运行摘要的SHA256清单见 `experiments/current_verified_result.json`。

原始视频、训练裁剪图、GT、优化器断点、基础镜像、训练vendor、引擎缓存、聊天原文与连接凭据不入Git。优化器断点和完整交付ZIP已在本地与开发实例备份。Git历史依现存记录重建，采用当前归档时间；各阶段明确区分成功、失败和弃用，不伪造过去的提交或缺失权重。

最终对照见 `docs/FINAL_RESULT.md`、`history/21_robust_global_identity.md`、`history/22_ballistic_contact_rescue.md`，当前完整证据位于 `experiments/round8/`；前七轮和全部未采用方案、原交付及哈希保留，当前版本以第八轮清单为准。
