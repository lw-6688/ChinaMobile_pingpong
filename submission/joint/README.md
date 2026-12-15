# 火眼金睛双任务交付说明

东莞理工学院悟空战队，2026 年 12 月 15 日。平台开发实例的参赛工程位于 **`/participant`**。乒乓球采用首帧亮度自适应、网带复核 V3，篮球采用第十一轮双卡跟踪。两任务共用官方入口 `/participant/run_all.sh`，各自从 `participant.solution:Solution` 启动。

[双卡验收结果](results.json)　[逐文件校验清单](SHA256SUMS)　[方案与技术报告](../../docs/technical/final_plan.md)　[材料核对](../../docs/competition/决赛交付核对.md)

## 12 月 15 日验收

| 任务 | 视频与帧数 | 首轮 / 复跑 / 迁移后 FPS | 首轮总用时 | 公开集本地复算 |
| --- | --- | --- | --- | --- |
| 乒乓球 V3 | 15 段，2,109 帧 | 66.1 / 64.9 / 63.8 | 211.0 秒 | F1 1.0000，92 命中、0 误报、0 漏报。另 1 行匹配 v000117 的不计分点 |
| 篮球第十一轮 | 2 段，1,500 帧 | 75.3 / 65.3 / 70.5 | 352.9 秒 | 10,899 框，严格 IDF1 0.8993、MOTA 0.8228，161 次身份切换 |

- 两项官方完整性、环境和方案自检通过。联合入口完成三轮，均无非法输出、跳过或 CPU 解码回退。各任务三轮预测哈希一致。第一轮从空引擎目录启动，第二轮只复用引擎。第三轮在旧实验迁走后清空非必要环境变量，使用同批引擎和挂载盘输入再次运行。最早因终端暂停而中断的预检没有计入。
- 实例为 AMD EPYC 7513 和两张 RTX 4090，赛题列出的正式 CPU 为 Intel。Ubuntu 22.04.5，torch 2.1.2+cu118，NumPy 1.26.4，TensorRT 8.6.1，ONNX Runtime GPU 1.18.1。前两轮和自检以 300 毫秒间隔采样，显存最大观测值分别为 9,106 和 1,676 MiB。首轮双任务输出约 14.9 MB，含生成的引擎。工程文件共 93,342,035 字节，平台实际镜像增量待保存后核对。
- TensorRT 构建时提示 INT64 转换和极小 FP16 权重舍入。本次与 12 月 14 日 V3 缓存推理相比，93 条记录的视频及帧号一致，坐标最大偏差约 0.35 像素。篮球比初赛第十一轮多 4 个误框、3 次身份切换。不同引擎间不保证逐字节复现，以本次实测为准。
- 原始日志、预测、校验和评分在本机 `releases/joint/evidence.tgz`，第三轮见 `standalone.tgz`。同名文件另存于实例挂载盘的 validation 目录。两项在本机按原始公开标注独立复算，结果与实例一致。板端 57 项单元测试通过。以上不代表官方隐藏集成绩。
- 原实验完整备份 `finaldual.tar` 已核对 982 个条目和整包 SHA-256，摘要为 `46d98d732b55b58507f0caff121d9a0627ad42c5dd8fd9c799c73fdb6c140795`。原位置已移除。

## 交付边界

| 位置 | 内容 | 使用方法 |
| --- | --- | --- |
| 实例 `/participant/` | 80 个运行文件，含双任务框架及 6 个 ONNX | 咪咕仝学平台保存当前开发实例镜像时使用 |
| 本机 `releases/joint/Wukong-V3-R11.zip` | 相同的 80 个文件，带 Linux 权限 | 用于备份、恢复及重新构建。不能作为 Docker tar 上传 |
| 本机 `submission/joint/` | 清单、记录和 V3 的两个差异文件 | 仅供审计。不要只复制这两个 Python 文件 |
| 实例挂载盘 `/mnt/storage/Wukong-20261215/` | release 存放工程备份，validation 存放公开数据和验收证据，finaldual.tar 保留原实验 | 提交时排除挂载盘。运行工程不依赖该目录 |

压缩包共 84,741,421 字节。SHA-256 为 `dfd70fe0fd9e39211dcc96e2e14b0edcef2a8ab39925eb10d62de4ef667b177e`。旧版 `releases/final/` 只有乒乓球，初赛双卡包的乒乓球版本更旧，两者都不可替代当前联合工程。

```text
/participant/
├── run_all.sh
├── pingpang/
│   ├── .integrity.json, integrity.py, run.py, run.sh, validate.py
│   ├── core/, scripts/
│   └── participant/
│       ├── solution.py 及推理模块
│       ├── configs/  contact.json, table.json
│       └── weights/  ball.onnx, table.onnx, rtmo-s.onnx
└── basketball/
    ├── .integrity.json, integrity.py, run.py, run.sh, validate.py
    ├── core/, scripts/
    └── participant/
        ├── solution.py 及检测、分类、外观关联模块
        ├── configs/  detector.json, sequence.json
        └── weights/  player.onnx, clf.onnx, reid_half.onnx
```

平台运行时提供输入和输出位置。默认读取 `/participant/input/{pingpang,basketball}/`，结果写到对应的 `/participant/output/` 子目录。不要把公开集、答案、历史预测、预建引擎、演示素材、宿主机凭据或外部软链接放进提交目录。两张 GPU 均需可见，篮球将外观模型放在 GPU 1。

## 在开发实例复跑

以下命令从任意工作目录运行。校验和评分文件在工程外，验证时会新建一个独立输出目录。直接使用默认解码和默认方案，不依赖实验脚本或已编译引擎。

```bash
set -euo pipefail
B=/mnt/storage/Wukong-20261215
V="$B/validation"
PY=/opt/conda/envs/conda_env/bin/python3
export PYTHONDONTWRITEBYTECODE=1
"$PY" "$B/release/verify_joint.py" /participant "$B/release/SHA256SUMS"
(cd "$V" && sha256sum -c --quiet public.sha)
for t in pingpang basketball; do
  "$PY" "/participant/$t/integrity.py" --verify
  LD_LIBRARY_PATH="/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}" \
    "$PY" "/participant/$t/scripts/check_env.py"
done
OUT=$(mktemp -d "$V/run.XXXXXX")
/participant/run_all.sh "$V/input" "$OUT" </dev/null
for t in pingpang basketball; do
  "$PY" "/participant/$t/validate.py" --manifest "$V/input/$t/manifest.json" \
    --predictions "$OUT/$t/predictions.jsonl"
done
"$PY" "$V/pp_eval.py" --manifest "$V/input/pingpang/manifest.json" \
  --gt "$V/input/pingpang/gt_public.jsonl" --pred "$OUT/pingpang/predictions.jsonl" --json
"$PY" "$V/bb_eval.py" --manifest "$V/input/basketball/manifest.json" \
  --gt "$V/input/basketball/gt_public.jsonl" --pred "$OUT/basketball/predictions.jsonl" --fp-strict --json
```

两项均应退出 0，`run_status.json` 的 status 均为 ok，分别处理 15 段 2,109 帧和 2 段 1,500 帧，failed、skipped、cpu_fallback、n_errors 均为 0。框架内置的 `check_solution.py` 会写入脚本所在目录，本次在逐文件一致的副本上运行，避免污染交付树。评分器仅在推理结束后读取公开标注，分数用于本地对照。

## 恢复与重建

在空白平台实例上，先确认官方基础环境和依赖齐全，核对 ZIP 摘要，再从根目录解压一次并核对清单。解压后应直接存在 `/participant/run_all.sh`。已有工程请先单独备份，避免叠加旧文件。若选择本地 Docker 提交路线，必须另用组委会 `sport-base:v1` 构建，设置上述入口，完成 GPU 验证后用 `docker save` 导出。当前平台实例路线不需要在容器中再启动 Docker。

本机仓库根目录可执行以下命令。输入是含官方联合入口和两份完整性清单的外层工程，另需原网带 ZIP 和初赛第十一轮模型。构建仅采纳官方保护文件、指定的代码、权重和配置，并检查函数内部相对导入。

```powershell
python tools/build_joint.py D:/participant/participant releases/joint
python tools/verify_joint.py releases/joint/Wukong-V3-R11.zip submission/joint/SHA256SUMS
```

恢复旧实验时，将 `finaldual.tar` 和 `finaldual.sha256` 放在同一目录，先执行 `sha256sum -c finaldual.sha256`。该包保留原始绝对软链接，只有需要恢复旧实验时才在空闲的 `/root/finaldual` 路径还原，不能解压到当前提交目录中。
