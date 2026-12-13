# tools/train/ — 乒乓球球检测器训练管线

目标：用 154 条训练视频的 ball 标注，自训一个热图检测器，替换官方参考的
`ball.onnx`（参考明确声明"接入样例，非精度基线"）。

## 设计

- **输入**：连续 3 帧因果栈 `(1,9,H,W)`，RGB，ImageNet 归一化
  - H/W = 432×768（16:9），比参考的 288×512 分辨率高 → 小球更清晰
  - 训练 720p 与评测 1080p 都按高度归一化到同一尺寸，尺度一致
- **输出**：当前帧单通道概率热图 `(1,1,H,W)`（Sigmoid 已烘焙进 ONNX，无滞后）
- **模型**：轻量 U-Net（`pp_model.py`，base 可调）
- **损失**：CenterNet 风格 focal（`pp_train.py`）
- **增强**：随机缩放/平移、亮度对比度、运动模糊、高斯噪声、JPEG 压缩
  —— 专治"训练 720p / 评测 1080p"的域间隙与高速运动模糊

## 运行（平台实例上）

```bash
# 假设已解压训练集到 /workspace/pp_train_data
cd /participant/tools/train
bash run_train.sh /workspace/pp_train_data 40
```

脚本依次：建索引 → **冒烟测试**（2 分钟，验证代码能跑）→ 正式训练。
先跑冒烟，确认无误再让它跑正式训练（40 epoch，4090 上约 1–3 小时）。

## 产物与集成

| 文件 | 作用 |
|---|---|
| `ball_new.onnx` | 检测模型 |
| `ckpt_ball/best.pt` | 最佳权重 |
| `ckpt_ball/log.jsonl` | 逐轮 `val_loss / ball_recall@8px / fp_rate`，监控是否过拟合 |

集成（把训练好的模型送回参赛者代码区）：

```bash
cd /participant
cp pingpang/participant/weights/ball.onnx pingpang/participant/weights/ball_ref.onnx.bak
cp tools/train/ball_new.onnx pingpang/participant/weights/ball.onnx
cp tools/integrate/ball_detector.py pingpang/participant/ball_detector.py
cp tools/integrate/solution.py     pingpang/participant/solution.py

# 验证
bash tools/selftest.sh pingpang     # 看 F1 是否超过参考基线
```

> 注意：`tools/integrate/solution.py` 是"无滞后"版（新检测器不再滞后 1 帧），
> 与官方 `participant/solution.py` 不同（官方减了 1 帧）。务必两个文件一起替换。

## 调参旋钮

- `--H/--W`：分辨率（越大越准越慢，需能被 8 整除）
- `--base`：模型宽度（16 更快 / 32 更准）
- `--sigma`：热图高斯半径（球在场上的像素半径附近，默认 2.0）
- `--epochs/--batch/--lr`：常规训练超参
- `--val-ratio`：验证集比例（按 clip 划分，防同源泄漏）

## 常见问题

- 冒烟就报错：把 traceback 发出来，通常是路径 / 依赖 / 视频编解码问题。
- `ball_recall@8px` 上不去：加大 `--W`（如 960）或 `--base 32→48`。
- `fp_rate` 高：提高 `--sigma` 或用更多负样本（含无球帧的片段）。
