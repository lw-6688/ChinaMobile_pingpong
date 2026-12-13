# 项目交接

## 2026-12-13

- [决赛交付](../submission/README.md)采用网带复核版。完整覆盖包包含三份权重。验收记录与代码一起保存在 `submission/`。
- [鹰眼开发](../eagle_eye/README.md)推进到第 30 轮。默认仍用原图和 continuity。现场候选使用 cached、自动提亮、混合姿态后端和台面补查，预读 8 帧、相机缓冲 6 帧。用 `online-stress` 同时跑真实采集与录像推理，实打切换到 `online-camera`。两分钟压测有 1 次采集缺口，下一步对齐总线计数、验证新场地和实打到显示的延迟。详见[答辩证据](defense/README.md)。
- [初赛归档](../archive/preliminary/README.md)保留当时的工具、模型和快照，历史相对路径以该目录为根。旧版决赛环境与暂停的队列说明见[历史交接](../archive/final_stage/HANDOFF.md)。

| 原位置 | 新位置 |
| --- | --- |
| `final_stage/source/verified_final/` | [submission/src](../submission/src/) |
| `final_stage/experiments/eagle_eye_jetson/` | [eagle_eye](../eagle_eye/README.md) |
| `final_stage/nano_baseline/` | [experiments/nano_baseline](../experiments/nano_baseline/) |
| `final_stage/source/verified_v4...v6` | [archive/final_stage/versions](../archive/final_stage/versions/) |
| 初赛 `analysis`、`participant`、`history`、`experiments`、`tools` | [archive/preliminary](../archive/preliminary/) |
