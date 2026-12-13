# 项目交接

## 2026-12-13

- [决赛交付](../submission/README.md)采用网带复核版。完整覆盖包包含三份权重。验收记录与代码一起保存在 `submission/`。
- [鹰眼开发](../eagle_eye/README.md)推进到第 20 轮。自动提亮通过 `INPUT_TRANSFORM=auto` 选择，默认仍用原图。下一步需要验证新场地与真实击球延迟，并排查相机采集缺口。详见[答辩证据](defense/README.md)。
- [初赛归档](../archive/preliminary/README.md)保留当时的工具、模型和快照，历史相对路径以该目录为根。旧版决赛环境与暂停的队列说明见[历史交接](../archive/final_stage/HANDOFF.md)。

| 原位置 | 新位置 |
| --- | --- |
| `final_stage/source/verified_final/` | [submission/src](../submission/src/) |
| `final_stage/experiments/eagle_eye_jetson/` | [eagle_eye](../eagle_eye/README.md) |
| `final_stage/nano_baseline/` | [experiments/nano_baseline](../experiments/nano_baseline/) |
| `final_stage/source/verified_v4...v6` | [archive/final_stage/versions](../archive/final_stage/versions/) |
| 初赛 `analysis`、`participant`、`history`、`experiments`、`tools` | [archive/preliminary](../archive/preliminary/) |
