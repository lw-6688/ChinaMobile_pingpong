# 乒乓球多视角落点检测与鹰眼系统

先打开 `tests/results1/review.html`。点击“上一帧”“下一帧”或“¼ 倍速”，再切换右侧的遮挡样例。离线演示无需联网或安装软件。完整图文操作见同目录《鹰眼系统使用说明书》Word 和 PDF 版。

## 在普通电脑上运行

以下命令均在解压后的 EagleEye 根目录执行。使用 Linux 和 Python 3.10–3.12。请将本地 CPU 环境与比赛镜像、Jetson 的环境分开，避免覆盖设备上支持硬件加速的包。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python check.py --output demo01
```

运行结束打开 `demo01/review.html`。传入自己的录像时，把下行的文件名和机位角度改成实际值，支持 0、45、90 度，各路视频独立处理。每次使用空目录。

```bash
python video.py match.mp4 --angle 45 --output match01
```

- 完整结果见 `predictions.jsonl`。坐标以原图左上角为原点，帧号从 0 开始。复核页最多展示前 40 个落点及每个落点前后各 5 帧，画面已嵌入 HTML，分享前确认已获授权。
- 检查 `run_status.json` 和 `run.log`。外层 check.py 会拒绝跳过、少帧、处理失败或输出格式有误的结果。PASS 表示流程和格式通过，仍需核对落点。
- 如已有兼容的 GPU 环境，可追加 `--backend cuda` 或 `--backend trt`。CPU 依赖清单不含 GPU 运行库。指定 GPU 但初始化失败时，请检查对应运行库和驱动。
- 自定义批次可用 `python check.py --input 数据目录 --output batch01`，清单格式见 `tests/cases/manifest.json`。只使用可信来源的本地数据。

## 用文件模拟场馆逐帧输入

```bash
python eagle_eye/src/replay.py three-stage --manifest tests/cases/manifest.json --output stream01 \
  --queue-depth 4 --prepare-ahead --views cached --early-retry --online only \
  --adaptive-delay --visual-review --refresh-surface --analysis --save-track
```

打开 `stream01/online.jsonl` 核对落点帧 frame_id 和发布帧 emit_frame。`pipeline.json` 记录各段处理耗时。使用 online only 时以 online.jsonl 为准。随包示例在 `tests/online`，其中 pipeline.json 内的源视频路径已改为工程相对路径。

新增的 local_runner.py 支持随包 512×288 小球模型、清单和相机输入，电脑默认 CPU。旧版特殊实验模式（注入回合、拆分姿态模型、CUDA Graph）仍需外部 benchmark 和相应资源，具备原环境才设置 `EAGLE_EXTERNAL_BENCHMARK=1`。

## 现场部署

仅在匹配的 Jetson 上操作。需要支持 GStreamer 的 OpenCV、NVIDIA 硬件编码插件、支持 CUDA 的 ONNX Runtime、NumPy、PyAV、MediaMTX（随包配置标注 v1.22.1）、systemd 和可用的相机。请勿将本地 headless OpenCV 安装到板端环境。

1. 检查电源和散热。先核对 `eagle_eye/service/power.py` 中的模式 0、固定频率和设备节点是否适配本机。仅在确认模式 0 为 MAXN、散热满足要求且需要安装服务时执行 `sudo bash eagle_eye/service/install-power.sh`。该命令会写入系统目录并启用、重启 eagle-power。已有服务无需重复安装。
2. 修改 `eagle_eye/service/config.json` 的 worker_env。CAMERA_INDEX 默认 4，也可添加 CAMERA_DEVICE 指向 /dev/v4l/by-id/ 中实际的彩色相机，后者优先。核对 1080p、30 FPS、YUYV 格式和实际 ANGLE。板端默认 PP_BACKEND 为 cuda。
3. 在工程根目录运行 `mediamtx eagle_eye/service/mediamtx.yml` 并保持运行。另开终端，进入工程根目录，以普通用户执行下列命令。如已有对应系统服务，请勿重复启动。随包的用户服务模板包含原部署路径，使用前须按本机修改。

```bash
python3 eagle_eye/service/server.py --set-password
python3 eagle_eye/service/server.py
```

4. 设置 12–128 位密码，只在可信局域网打开 `http://设备IP:8080/admin`。管理页使用 HTTP，请勿开放到公网。先短时开场，检查观看码、视频、录像增长和停止后文件能否播放。
5. 相机短暂读取失败会重试，持续断开需检查设备并重新开场。录像低于 256 MiB 剩余空间时拒绝启动，超过 12 秒无增长会提示。失败时保留文件并查看场次目录下的 worker.log。云端默认关闭，多段录像需要逐段选择上传。不要将密码、令牌或真实场馆录像打入参赛包。

## 比赛接入

[中国移动 AI+高校创智计划 AI 技术赛道参赛细则](https://ai.migudm.cn/interactive/rules/AI技术赛道参赛细则.html) · [赛题资源入口](https://yun.139.com/shareweb/#/w/i/2xG3smej8Wf33)

本包是单项开发和演示工程。公开初赛细则要求保留官方框架。使用组委会的完整 participant.zip，在副本中仅合并 `participant/pingpang/participant/` 内层代码、configs、weights 到相同位置。保留其他任务和官方自检入口。当前入口 solution.py 以 final_stage/source/verified_final 版本为基础，经过适配。final_stage、experiments、analysis 为历史材料，运行时无需替换为这些目录的代码。

比赛默认按 TensorRT 推理小球、CUDA 复核姿态。勿把本地 PP_BACKEND=cpu 带入比赛。按官方工程运行 check_env.py、check_solution.py 和 /participant/run_all.sh，使用公开验证集核对结果。走本地镜像方式时使用官方 sport-base_v1.tar 和规定入口。决赛材料以组委会另行通知为准。提交前由团队复核代码、模型来源、授权与原创性要求。

## 复测记录

```bash
python tests/regression.py
python participant/pingpang/integrity.py --verify
python check.py --verify-only tests/results1
sha256sum tests/results*/predictions.jsonl
```

本次 CPU 测试使用 Python 3.12。三轮各 4 段合成视频、46 帧，均输出 2 条，三份预测文件逐字节相同。运行记录位于 tests/results1、results2、results3。新测试可再次运行 check.py 并指定新目录。

|合成片段|设计落点|实际输出|观察|
|---|---|---|---|
|bounce|第 7 帧 (598, 500)|第 7 帧 (597.15, 499.23)|相距约 1.15 像素|
|occluded|第 7 帧 (598, 500)|第 6 帧 (563.72, 476.63)|提前 1 帧，相距约 41.48 像素|
|empty、straight|无|无|两个负样例均无输出|

模拟逐帧处理产生相同两个事件，在第 13 和第 12 帧发布。后续 6 帧是这组样例的观察值，不能代表端到端时延。回归脚本另测不同分辨率、已知球台框下的台外过滤、分离热峰、录像状态及中断检测。录像接口采用模拟测试。

本次合成场景未检出真实球台，没有真人姿态标注。模型可运行不代表识别准确。尚未在官方验证集、比赛双卡环境或 Jetson 实机上评测。现场仍需测试遮挡、击拍、擦网、多球、光照变化、长时间录像及断线恢复。

完成三轮测试后，主程序和回放入口增加了 ONNX Runtime 遥测关闭调用。该改动已做导入模拟测试和语法检查，未重跑模型。需要严格隔离时，请在装好依赖的断网环境中运行。
