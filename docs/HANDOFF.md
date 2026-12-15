# 项目交接

## 2026-12-15 双任务决赛验收

当前平台工程为 `/participant`，仅含乒乓球 V3、篮球第十一轮及官方框架。以[联合交付说明](../submission/joint/README.md)、[正式报告](technical/final_plan.md)和[提交核对](competition/决赛交付核对.md)为准。旧实验目录已逐项核对并迁至挂载盘，恢复位置见联合交付说明。下方历史记录的单项覆盖包、未跑双卡和方案草稿均为当时状态。

队长构建包 `releases/悟空战队-决赛镜像构建包-V3-R11.zip` 在根目录评测工程之外新增独立的 `orin-nx/` 目录，包含 Orin NX 应用系统源码、场馆服务、前端、ONNX 权重、RTMO-S 拆分模型、57 项单元测试和板端实验证据。该目录与 `participant/` 分离存放，不参与 Docker 构建或平台 `/participant` 部署；说明见包内 `orin-nx/README.md` 与 `队长先读.txt`。

12 月 15 日晚补齐方案文档：新增作品名称与定位、目标用户、应用场景、核心功能、技术方案总览、作品创新点、相较现有方案与通用产品的增量价值、局限与适用边界，重生成 Word/PDF（8 页）。技术详解版 PPT 第 15、17 页、逐页讲稿与现场演讲稿同步为双卡公开集实测和 V3 五组压力测试结果，重生成 PDF；旧答辩修订版临时锁文件已清理。完整演示视频、平台镜像提交与答辩邮件仍待完成。

## 2026-12-14 决赛材料与修复

- 新增[决赛赛制通知](competition/决赛赛制通知.md)、[决赛评分规则](competition/决赛评分规则.md)、[评分口径说明](competition/评分口径说明.md)和[决赛方案文档草稿](technical/final_plan.md)。正式评测目标为 **2×RTX 4090**，单卡公开集结果仅作本地复跑参考。
- 修复 `test_stream_tap.py` 与默认隐藏拖尾不一致：57 个单测全部通过；更新服务说明并修正 `eagle_eye/stream/README.md` 两个断链。
- Orin NX 清理临时实验产物到 `~/archive-20261214`，并删除旧 `pingpong-*` 与 `mediamtx.tar.gz`（归档约 18 MB），部署目录仅保留运行文件并同步 README；三项服务保持 active。
- 清理 `archive/preliminary` 重复大权重与预测文件 172 个（约 1.38 GB），规范副本与删除映射见 `archive/preliminary/DUPLICATE_FILES.json`；工作区跟踪文件约 247 MB。
- Hugging Face `Vociepeak/ChinaMobile_pingpong` 已核验：最终覆盖包、V4/V5/V6、待续源码、验收记录、round14.csv 和视频齐全；同步更新了 `validation/` 下过时的路径文档到 revision `16ea9bf56c1f`。
- 决赛仍需补齐：正式方案文档定稿、完整演示视频、决赛 PPT、咪咕仝学平台提交/部署信息和答辩邮件材料；双卡官方复跑与隐藏集成绩待验证。

## 2026-12-14 场馆服务 V1.0

当前部署在 Orin NX 的 `~/eagle-eye-v1`，由 nvidia 的 systemd 用户服务 eagle-eye 和 eagle-media 启动。使用[新版操作和部署说明](../eagle_eye/service/README.md)，下方 12 月 13 日的 root 启动、固定观看地址和前端延时绘制方案仅作历史记录。前台登录管理页后开场，直播就绪后显示每场专属二维码。编码前按帧号绘制，推理仍使用第 30 轮 cached。现场重点核对高性能模式、采集缺口、真实击球、手机兼容性和长时稳定性，见[验收记录](../eagle_eye/benchmarks/service-v1/README.md)。

## 2026-12-13 本地服务层

板端增加[本地服务层](../eagle_eye/service/README.md)：管理页开场/计时/结束，`/view` 手机观看页走 WebRTC 并在 canvas 叠加落点（事件经 SSE 推送，按 `video_delay_ms` 对齐视频延迟），无云依赖。会话自动切换 MAXN、绑 USB 中断，结束或服务退出时恢复 25W。2 分钟端到端试跑通过：开场→推流→事件→自动收场→功耗恢复。服务以 root 运行，需 `HOME=/home/nvidia`。管理员鉴权、回放录像、支付未做。

## 2026-12-13 直播推流 P0

板端旁路 NVENC + mediamtx 局域网推流跑通，算法不动。空场 3,600 帧零采集缺口，注入对打 1 次缺口与无推流基线相同，3,600 帧全部写出、零丢帧。编码线程需避开 USB 中断核，脚本已自动处理。详见[直播推流](../eagle_eye/stream/README.md)。下一步：25W 长时会话、现场实打、手机端播放。

## 2026-12-13 鹰眼收尾

算法冻结在第 30 轮 cached 配置，不再改模型、规则和默认参数。继续优化已验证会损失召回（`priority` 公开集多漏两球），全部单测通过。

现场只剩三项验证，均不改代码：

- [ ] 真实击球时切换 `online-camera`，测采集到屏幕显示的端到端延迟
- [ ] 对齐相机总线计数与取流帧数，确认两分钟压测的 1 次 66.72 ms 缺口是否丢失整帧（疑似 PCIe 非致命错误，需单独排查）
- [ ] 新场地实拍一轮，核对自动提亮条件和落点判定是否仍成立

冻结依据：[cached 公开集](../eagle_eye/benchmarks/pose-results/surface-public/score.json) F1 0.9892、33.33 FPS，读帧至判定 P95 347 ms；第 20 轮自采 F1 0.8621、35.62 FPS。以上均为回放数据，实打效果待上述三项验收。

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
