# 决赛提交

**当前提交为[乒乓球 V3 与篮球第十一轮联合工程](joint/README.md)**。请使用双任务工程及其[验收记录](joint/results.json)。下方旧包是构建 V3 所用的乒乓球基础版本，缺少篮球和联合框架。

## 历史基线 · 网带复核版

[下载最终覆盖包](https://huggingface.co/Vociepeak/ChinaMobile_pingpong/resolve/main/releases/final_stage/%E4%B9%92%E4%B9%93%E7%90%83%E5%86%B3%E8%B5%9B%E6%9C%80%E7%BB%88%E7%89%88-%E7%BD%91%E5%B8%A6%E5%A4%8D%E6%A0%B8.zip) · [交付清单](manifest.json) · [验收记录](verification/verified_final.json) · [评测对照](verification/round14/evaluation.csv)

1. 使用本地 `releases/final/乒乓球决赛最终版-网带复核.zip` 或从上方链接下载。核对 SHA-256 为 `851a0e51d630c354488e7cf18c054abcc28c84c52cb8928c194dce444f602743`。
2. 将包内 `participant/pingpang/participant/` 覆盖到官方决赛工程同名目录，保留官方入口、核心框架和完整性清单。
3. 在支持 TensorRT 和 ONNX Runtime CUDA 的比赛环境使用默认入口 `participant.solution:Solution`。程序按可见 GPU 数量分配原图与镜像。

[src](src/) 保留源码、配置与来源说明。完整包另含 `ball.onnx`、`table.onnx`、`rtmo-s.onnx` 三个模型。仅复制 Git 源码会缺少权重。

正式评测环境为 **2×RTX 4090**；双卡入口会按可见 GPU 数量把原图分支放在 GPU0、镜像分支放在 GPU1。当前仅完成单张 RTX 4090 本地复跑：公开集两次均命中 92 个落点，误报和漏报均为 0，两次输出完全一致，速度为 65.6 和 69.3 FPS。正式双卡环境复跑和隐藏集成绩仍待平台验证。版本演进见[决赛归档](../archive/final_stage/README.md)。
