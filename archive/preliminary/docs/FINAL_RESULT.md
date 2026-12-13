# 第十一轮双卡结果

| 任务 | 精度 /75 | FPS | 总分 /100 |
|---|---:|---:|---:|
| 乒乓球，沿用第八轮已验证结果 | 66.380 | 59.4 | 91.380 |
| 篮球，严格计入全部误框 | 65.189 | 55.5 | 90.189 |

以上是公开集本地估算，两项独立排名，未提交平台。篮球正式入口完整复测69.7/55.5 FPS，按较慢者报告；两次与两个候选预测逐字节一致。2视频1500帧、10895行、0非法、GPU解码无CPU回退，两卡实际计算均通过。乒乓球推理文件完全未变，59.4 FPS沿用原已验证计时。

相对第十轮仅增0.048分：少10个误框，正确框、漏框、身份切换均未变。场景模型学习率减半为5e-6，预定追加20/40次检查点得分相同，采用20次版本。仍只训练末端三个参数张量，累计变化锚定最初模型且不超过0.5%，其余241个状态张量及BN统计不变。官方源训练8400帧与六场留出1800帧比赛隔离；没有用公开GT训练或按帧补答案。当前阈值0.0009228561772033554，与新模型配套。

覆盖包：`视觉方案覆盖双卡_20261011.zip`，26文件，43,398,238字节，SHA256 `5874276467fa49aae29aade44f6b4d0ecc15254ee2824a44a71ecf3e30c46a6a`。内层目录为`participant/{task}/participant/`，需要两张可用GPU；相对第十轮仅变更篮球`weights/clf.onnx`及`configs/sequence.json`，可覆盖原官方工程。旧覆盖包保留。

完整38文件备份：`contest_participants_round11_20261011.zip`，51,691,968字节，SHA256 `d441a9c228a88e9e07bcf28c4cea5e88e641d4e287a9af3f32ea9fa7cece1b42`。当前验收清单`experiments/current_verified_result.json`，部署前备份`/participant/small_changes_round11/backup_round10_before_round11`。本轮未生成新视频。

详细归因、被跳过的候选、训练约束、评测调度修复及逐次速度口径见README第十一轮和`experiments/round11/`；第十轮结果保留于[历史结果](FINAL_RESULT_ROUND10.md)。

## 当前交付资料

技术报告：[乒乓球落点检测与篮球球员跟踪技术报告.docx](乒乓球落点检测与篮球球员跟踪技术报告.docx)。
覆盖包下载：[视觉方案覆盖双卡_20261011.zip](https://huggingface.co/Vociepeak/ChinaMobile_pingpong/blob/main/releases/视觉方案覆盖双卡_20261011.zip)。
该包与验收版本内容一致；当前名称对应桌面交付名称。报告正文仅写最终方案与结果。
交付清单见 [CURRENT_DELIVERY.json](CURRENT_DELIVERY.json)。
