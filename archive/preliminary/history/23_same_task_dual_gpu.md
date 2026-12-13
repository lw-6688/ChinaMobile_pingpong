# 双卡验收、评分与覆盖包

| 任务 | 精度 /75 | FPS | 总分 /100 |
|---|---:|---:|---:|
| 乒乓球落点 | 66.380 | 59.4 | 91.380 |
| 篮球跟踪，严格计入全部误检 | 63.813 | 61.9 | 88.813 |

公开集本地估算，两项独立排名；速度分各25，尚非平台隐藏集成绩。每项正式完整复测两次，取较慢一次。乒乓球59.4/65.2 FPS，篮球61.9/62.7 FPS；全部合法、完整覆盖15视频2109帧及2视频1500帧。

## 文件对照

原覆盖包：`视觉方案覆盖_20261009.zip`，24个文件与第七轮一致。新覆盖包：`视觉方案覆盖_双卡_20261010.zip`，26个推理文件，43,398,212字节。所有共享模型权重与原包完全一致。

修改的3个文件：

- participant/basketball/participant/half_reid_encoder.py
- participant/basketball/participant/solution.py
- participant/pingpang/participant/solution.py

新增的2个文件：

- participant/pingpang/participant/dual_ball_vote_detector.py
- participant/basketball/participant/single_gpu_solution.py

新覆盖包SHA256：`c9691647e65cf316779a759743a09ad531c6d932707b563bdeeb96be83e71966`。完整38文件备份SHA256：`cf308c1a2c79813f0c58c00109bf421842a8e83e988316a8d05514329799d5b5`。解压新覆盖包到原工程根目录，覆盖内层participant；原包没有收录的官方基础文件继续来自原工程。先运行两项`integrity.py --verify`及`check_env.py`，再用原run_all.sh运行。推理需要两张可用GPU，不需要GT、预测缓存或训练数据。

## 对照和视频

同机乒乓球单卡47.3、双卡候选59.6 FPS；篮球59.9、60.6 FPS。每题同机单卡/双卡/正式复测预测逐字节一致。篮球测速增幅小，可落在测量波动内；主要确证第二卡确实执行外观，不能据此声称精度提高。

导师视频采用完整候选的预测和逐帧计时，展示最近1秒处理吞吐，整体FPS为该候选完整任务（乒乓球59.6、篮球60.6）。动态值覆盖解码与逐帧处理；整体另计finish_video融合/关联。视频按原时长播放，所有标记来自预测，未读GT补点或框。视频保存在本机`导师展示/`，共84.4秒和60秒；GPU利用率、预测、评分和计时证据在`experiments/round8/evaluations/`。

算法和训练的第七轮细节保留于[上一轮结果](../docs/FINAL_RESULT_ROUND7.md)，本轮环境及调试细节直接见README。当前清单为`experiments/current_verified_result.json`。
