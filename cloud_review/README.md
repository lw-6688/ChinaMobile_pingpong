# 火眼金睛 · 云端赛后复盘服务

面向远端 RTX 4090 的赛后离线分析服务：接收场馆录像（可选附带 `analysis.jsonl` / `online.jsonl`），按可配置的帧间隔运行 RTMO-S 人体姿态推理，输出高帧率球员追踪、步法移动、身体姿态和挥拍事件报告，以及可选的骨骼叠加视频。

服务不参与官方评测，也不改动 Orin NX 板端冻结的实时推理链路。

## 目录

| 文件 | 作用 |
| --- | --- |
| `pose.py` | ONNX Runtime 推理封装，支持完整 `rtmo-s.onnx` 和板端拆分模型 `pose-conv.onnx` + `pose-decode.onnx` |
| `kinematics.py` | 17 关键点特征、球员追踪、站位/移动/挥拍事件 |
| `pipeline.py` | 视频逐帧解码、姿态采样、侧车解析、报告与骨骼叠加视频 |
| `jobs.py` | 单 worker 后台任务队列 |
| `server.py` | Flask HTTP API |
| `analyze.py` | 单视频命令行分析入口 |
| `check_env.py` | 4090 环境自检和推理延迟测试 |
| `tests/` | 单元测试与接口测试 |

## 模型

- 完整权重：`releases/*V3-R11*.zip` 内 `Wukong-V3-R11/orin-nx/models/rtmo-s.onnx`（37.8 MB）。
- 拆分权重：仓库内 `submission/joint/orin/pose-split/` 的 `pose-conv.onnx` + `pose-decode.onnx`（与 Orin NX 部署同源，默认自动使用，无需解压 ZIP）。
- 查找顺序：`--model` / `--split-dir` > `RTMO_MODEL` / `RTMO_SPLIT_DIR` > 仓库默认路径。显式指定不存在的文件会直接报错。
- 默认自动选择可用 provider（优先 `CUDAExecutionProvider`）。拆分模式固定把卷积 `pose-conv.onnx` 交给所选 GPU provider、解码留在 CPU，与板端约束一致；完整模型可在 GPU 上端到端运行。用 `--require-cuda` 或 `CLOUD_REQUIRE_CUDA=1` 强制 GPU，缺少 GPU provider 时直接失败，不静默回退 CPU。

## 4090 启动

```bash
cd <repo>
python -m pip install -r cloud_review/requirements.txt
python cloud_review/check_env.py --require-cuda
python cloud_review/server.py --host 0.0.0.0 --port 8090 --storage ./cloud_review_data --require-cuda
```

如果远端已经装好匹配 CUDA 的 `onnxruntime-gpu`，跳过 `pip install`。`check_env.py` 会打印 Python/OpenCV/Flask/ONNX Runtime 版本、可用 provider、实际使用 provider、模型来源和 1080p 输入下的单次姿态延迟。

可选完整模型：

```bash
python -c "import zipfile; zipfile.ZipFile('releases/悟空战队-决赛镜像构建包-V3-R11.zip').extract('Wukong-V3-R11/orin-nx/models/rtmo-s.onnx', 'cloud_review_models')"
python cloud_review/check_env.py --model cloud_review_models/Wukong-V3-R11/orin-nx/models/rtmo-s.onnx --require-cuda
python cloud_review/server.py --model cloud_review_models/Wukong-V3-R11/orin-nx/models/rtmo-s.onnx --require-cuda
```

常用环境变量：`CLOUD_STORAGE`、`CLOUD_INPUT_ROOT`（限制路径模式只能读取该目录）、`CLOUD_TOKEN`（要求 `X-API-Key` 或 `Authorization: Bearer`）、`CLOUD_DEFAULT_STRIDE`（默认 2）、`CLOUD_SWING_THRESHOLD`（默认 5.0 肩宽/秒）、`CLOUD_RENDER_OVERLAY=1`、`RTMO_PROVIDERS`、`RTMO_CUDA_DEVICE`。

## 直接命令行分析

```bash
python cloud_review/analyze.py clip.mp4 \
  --analysis session/results/analysis.jsonl \
  --online session/results/online.jsonl \
  --output out/clip --stride 2 --render-overlay --require-cuda
```

输出在 `--output` 目录：`report.json`、`poses.jsonl`，开启叠加后还有 `overlay.mp4`。

## HTTP API

| 方法与路径 | 说明 |
| --- | --- |
| `GET /health` | 服务、模型解析、可用/已加载 provider、任务计数 |
| `GET /api/jobs` | 任务列表 |
| `POST /api/jobs` | 创建任务，支持 JSON 路径模式或 multipart 上传 |
| `GET /api/jobs/<id>` | 状态、阶段、进度、摘要、产物列表 |
| `GET /api/jobs/<id>/report` | 完成后读取完整 `report.json` |
| `GET /api/jobs/<id>/poses` | 下载逐采样帧关键点 `poses.jsonl` |
| `GET /api/jobs/<id>/overlay.mp4` | 下载骨骼叠加视频（任务开启叠加时） |

JSON 路径模式（文件在服务器上）：

```bash
curl -s -X POST http://127.0.0.1:8090/api/jobs \
  -H 'Content-Type: application/json' \
  -d '{"video_path":"/data/clip.mp4","analysis_path":"/data/analysis.jsonl","online_path":"/data/online.jsonl","stride":2,"render_overlay":false}'
```

板端管理页“上传云端”会向本接口发送 multipart（`video`、`analysis`、`online`、`stride`、`render_overlay`），配置 `X-API-Key` 后与 `cloud.token` 对应。

multipart 上传模式（字段 `video` 必填，可选 `analysis`、`online`，可选参数 `stride`、`max_frames`、`render_overlay`、`swing_threshold`）：

```bash
curl -s -X POST http://127.0.0.1:8090/api/jobs \
  -F video=@clip.mp4 -F analysis=@analysis.jsonl -F online=@online.jsonl -F stride=2
```

轮询：

```bash
curl -s http://127.0.0.1:8090/api/jobs/<id>
curl -s http://127.0.0.1:8090/api/jobs/<id>/report
curl -s -o poses.jsonl http://127.0.0.1:8090/api/jobs/<id>/poses
```

任务状态为 `queued` / `running` / `done` / `error`，进度字段为 `stage`、`processed_frames`、`total_frames`、`percent`。后台单 worker 顺序执行，上传文件和产物保存在 `<storage>/jobs/<id>/`。

## 报告内容

- `video`：分辨率、帧率、读取帧数、姿态采样帧数、`stride` 与 `pose_hz`。
- `source`：侧车文件、机位角度、球台四角与是否可用、球轨迹点数、侧车错误数。
- `landings`：`online.jsonl` 落点投影到球台后的左右半台/深浅/左右路分类与汇总。
- `players.left` / `players.right`：追踪样本数、站位/屈膝/侧倾/膝角/肩轴旋转、移动距离/速度/范围/热力网格、挥拍次数、惯用手、峰值腕速。有球台四角时用米和台面坐标，否则退化为肩宽倍数和图像坐标。
- `swings`：按腕部中心速度局部峰值提取的挥拍事件，含帧号、时间、左右半台、手臂、归一化腕速、腕高/横向偏移、肘角、肩轴角、附近球距离与 `near_ball`。
- `poses.jsonl`：`meta` 一行加逐采样帧关键点（17×3，原图像素坐标），供前端骨骼回放或二次分析。
- `overlay.mp4`：可选骨骼、追踪编号和挥拍标记叠加视频。

挥拍检测阈值默认 5.0 肩宽/秒，按当前视频帧率和 `stride` 采样；真实比赛素材上可通过 `swing_threshold` / `CLOUD_SWING_THRESHOLD` 调节，或基于 `poses.jsonl` 离线调参。报告为训练/复盘参考，不替代人工判定。

## 与板端数据对接

板端会话目录 `~/.local/share/eagle-eye/sessions/<场次>/results/` 中的 `analysis.jsonl` 提供 `meta`、`table`、`track` 记录，`online.jsonl` 提供落点记录，可直接作为侧车上传。录像可从本机 MediaMTX 录制文件取得，或在开发/授权环境使用原始视频。

## 测试

```bash
python -m unittest discover -s cloud_review/tests -v
```
