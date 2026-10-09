# 复现与参赛边界

问题定位、实际失败原因、每层验收及本轮完整调试过程详见 [DEBUGGING.md](DEBUGGING.md)。本文保留环境契约和正式复现入口。

框架来自官方原始工程包，只版本保存，未修改 `core/`、`run.py`、`validate.py`、完整性锚点及联合入口。正式推理只依赖各任务内层参赛者代码、模型与配置，不读GT或公开预测缓存。分析与实验目录不属于提交推理代码。

基础组件保持torch2.1.2+cu118、numpy1.26.4、onnxruntime-gpu1.18.1、TensorRT8.6.1、onnx1.16.2、torchvision0.16.2+cu118。训练工具采用独立vendor和 `--no-deps`，不能覆盖这些基础组件；推理没有联网安装环节。

监督训练只使用官方训练集。篮球28场训练/6场验证，乒乓球按原视频来源隔离。通用COCO/ImageNet预训练仅作初始化，来源摘要保存在模型训练记录。公开GT仅在本地评测和错例诊断使用。官方训练集缺少直接触台事件标签，不把球检测框误当接触事件标签。

两项各有完整正式入口验证：乒乓球15视频/2109帧、篮球2视频/1500帧，输出无非法行；两项完整性校验、官方环境和方案自检均通过。评测运行和训练均使用单张4090，提交推理仍按题目最多两卡、单卡显存小于24GB、输出小于1GB、每任务7200秒限制执行。

第五轮最终正式代码：乒乓球精度64.662/75、55.0FPS、总分89.662；篮球严格精度59.693/75、52.1FPS、总分84.693。两项各重复完整正式运行两次，采用较慢运行，预测逐字节一致。篮球ORT CUDA执行FP16卷积、FP32归一化，门控阈值由独立训练比赛99%召回目标校准。两项环境契约不变；模型、关联和热图候选校准均不使用公开GT，末尾计算全部纳入原运行器测速。所有对照和交付哈希见FINAL_RESULT.md。

场景阈值和外观相似度阈值来自6场独立训练验证比赛；多帧球检测对照来自28条按原来源隔离的官方训练验证视频。新训练的高分辨率场景分类器完整记录在experiments/round2，但未进入正式参赛权重。

```bash
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
PY=/opt/conda/envs/conda_env/bin/python3
PYTHONPATH=/participant/pingpang "$PY" /participant/pingpang/scripts/check_env.py
PYTHONPATH=/participant/pingpang "$PY" /participant/pingpang/scripts/check_solution.py --input /participant/pingpang/public_data --solution participant.solution:Solution
PYTHONPATH=/participant/basketball "$PY" /participant/basketball/scripts/check_env.py
PYTHONPATH=/participant/basketball "$PY" /participant/basketball/scripts/check_solution.py --input /participant/basketball/public_data --solution participant.solution:Solution
```

远端开发辅助脚本通过 `CONTEST_SSH_HOST`、`CONTEST_SSH_PORT`、`CONTEST_SSH_USER`、`CONTEST_SSH_PASSWORD` 环境变量连接，不在源码中保存凭据。实验脚本包含当时开发目录名与输出路径，属于来源记录；需要复现实验时按自己的目录调整。当前正式方案采用相对 `weights/` 和 `configs/` 路径，不依赖这些开发路径。

开发时存在容器设备权限丢失问题，对应诊断和恢复脚本仅用于原获配开发设备，不进入参赛者代码或提交包。提交时只使用正式内层参赛者目录；排除开发历史、数据、训练工具及设备恢复辅助脚本。
