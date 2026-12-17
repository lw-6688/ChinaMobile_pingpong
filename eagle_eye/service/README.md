# 鹰眼 V1.0 · 单桌场馆服务

在 Orin NX 本地运行。手机无需安装 App。使用场馆内受信任的 Wi-Fi，前台建议走 USB 管理。当前使用明文 HTTP，不要映射到公网。持有本场链接的人在有效期内均能观看，请勿公开转发。

## 前台操作

1. 打开 `http://<板子IP>:8080/admin`，用管理员密码登录。登录有效期为 8 小时，可主动退出。
2. 选择 15、30、45 或 60 分钟并开场。准备时可取消。摄像头、推理、编码和 MediaMTX 都在更新后才开始计时。
3. 顾客连同一 Wi-Fi，扫描本场二维码。二维码优先使用板端 wlan0 地址，未找到时使用管理页地址。若路由器开启客户端隔离，手机可能无法连接。
4. 需要续时就选择分钟数并点击续时，本场累计上限 180 分钟。手动结束或倒计时归零时收回观看权限。旧码无法进入下一场。
5. 视频优先 WebRTC，连接失败重试后切换 HLS。前台播放且浏览器提供解码统计时，连续两个约 5 秒窗口低于 12 FPS 也会切换 HLS。手动切回 WebRTC 后，本页不再因低帧率自动切换，亦可手动切换。iOS 如未自动播放，请点画面上的播放按钮。在线页面数按 12 秒内访问过状态接口的页面实例估计。
6. 开场就绪后自动开始本地录像，可在本场进行中点击“停止录像”/“开始录像”手动控制；结束本场时若仍在录像会自动停止。停止录像后，或收场后，可点击“上传云端”把最近一段本地录像及侧车文件上传到 config.json 配置的云端服务。上传按钮需先配置 `cloud.url`，未配置时保持禁用。

观看地址每场变化，直接打开 `/view` 只会提示扫码。二维码与播放依赖都在本机。开场就绪后会自动录像并保存在板端本场目录 `recording/*.mp4`，由媒体服务按 72 小时清理；管理台可手动停止/重新开始录像，config.json 中 `auto_record` 可关闭自动录像。无支付、会员功能，云端上传需配置 `cloud.url`。

## 开机配网与热点模式

- 开机后不自动连接任何已保存 Wi-Fi，由系统服务 `eagle-netd` 自动开启设备热点 `OrinNX` 并启动强制门户 `http://10.42.0.1/`。热点仍使用 `OrinHotspot` 配置。
- 手机或电脑连接 `OrinNX` 后会自动打开配网页；如未弹出，手动打开 `http://10.42.0.1/`。页面列出附近 Wi-Fi 和已保存网络，选择并输入密码后设备切换到该局域网；切换期间热点关闭，约需 10–30 秒。连接失败会自动恢复热点并显示原因。
- 热点模式下管理台：`http://10.42.0.1:8080/admin`；配网成功后管理台：`http://eagle-eye.local:8080/admin` 或 `http://<新IP>:8080/admin`。管理台新增“切换配网热点”按钮，请先结束当前场次后使用。
- 已保存网络均设为不自动连接；需要更换局域网时重启设备即可回到配网热点，或通过管理台切换回配网热点。相关单元：`/etc/systemd/system/eagle-netd.service`、`/usr/local/lib/eagle-eye/netd.py`、`/etc/NetworkManager/dnsmasq-shared.d/eagle-captive.conf`。

## 板端部署

已配套 Python 3.8、JetPack 运行时、D435i、MediaMTX 1.22.1 和第 30 轮 cached 模型环境。将仓库中的 `eagle_eye/src` 和 `eagle_eye/service` 放在 `~/eagle-eye-v1/eagle_eye/` 下，保留目录结构。核对 config.json 中运行时、姿态模型路径、CAMERA_INDEX 和编码线程可用性。MediaMTX 可执行文件位于 `~/mediamtx-bin/mediamtx`。

首次安装用 nvidia 账户运行以下命令。已有管理密码时跳过设置密码一步。修改密码后需要重启 eagle-eye，重启会中止当前场次。

```bash
cd ~/eagle-eye-v1/eagle_eye/service
python3 server.py --set-password
mkdir -p ~/.config/systemd/user
cp eagle-eye.service eagle-media.service ~/.config/systemd/user/
loginctl enable-linger nvidia
systemctl --user daemon-reload
systemctl --user enable --now eagle-media eagle-eye
systemctl --user status eagle-media eagle-eye
```

两项服务以普通账户运行，系统启动后用户无需交互登录。管理密码使用 PBKDF2 加盐保存，文件为 `~/.local/share/eagle-eye/admin.json`。不要在仓库、配置或日志里保存明文。主进程拒绝以 root 启动。

### 高性能模式

本机 Orin NX 16GB 每次开场时启用 MAXN，GPU 维持 918 MHz，CPU 两簇默认 1804.8 MHz。系统服务在开机时待命，推理启动前才切换。请在没有进行中场次时，以 nvidia 用户运行安装脚本，在终端输入 sudo 密码。该脚本会重启 Web 服务。

```bash
cd ~/eagle-eye-v1/eagle_eye/service
bash enable-maxn.sh
systemctl is-active eagle-power
```

独立系统服务通过本地 nvidia 组套接字接收开场请求。切到模式 0 后运行 jetson_clocks，回读模式号、两个 CPU 簇和 GPU 的频率设置。验证失败时拒绝开场，不启动相机或计时。若找到 xHCI USB1 中断则绑定 CPU 2。场次结束或 Web 进程断开后尝试恢复原配置。保留系统温控和风扇调节，锁定频率设置不能保证热限或供电限制下的实际频率。

安装后验证开场时显示 MAXN、功耗和 FPS 数据，并核对结束后 `nvpmodel -q`、时钟和 IRQ 已恢复。出现异常查 `journalctl -u eagle-power`。频率检查针对当前 Orin NX 16GB 和 Jetson Linux R35.6.4。切换板型前需核对模式号、策略路径和额定频率。

### 降温与采集稳定性

板端已启用 NVIDIA 自带的 cool 闭环风扇曲线，在待机和开场时都生效。原配置和原状态备份在板端 /var/lib/eagle-cooling。换板重装时，在服务目录内用 sudo bash install-cooling.sh 安装功耗服务并切换曲线。sudo bash install-cooling.sh --restore 可恢复本次首次备份的风扇配置。脚本仅适配本板，需在空闲时执行。仍使用 nvfancontrol 自动控温。参考 [NVIDIA 风扇及功耗说明](https://docs.nvidia.com/jetson/archives/r35.6.0/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)。

config.json 中 cpu_khz 仅允许 0、1804800、1651200 或 1497600。0 表示完整 MAXN 时钟。其他档位在 MAXN 校验后设置并读回两簇 CPU 频率，GPU 保持 MAXN。read_depth 为采集预读队列长度，上限 16。worker_cpus 默认 1,3-7，避开 CPU 0 和 USB 中断核 2。worker_env 中 ANGLE 为机位角度（0/45/90，默认 0）；侧视机位长轴在画面中水平时设为 90，确保球台四角及中线的投影方向正确。analysis 中 pose_every 为姿态采样间隔帧数，topdown_every 为俯视图刷新间隔帧数，均须为正整数。恢复之前的调度设置可用 cpu_khz 0、read_depth 8、worker_cpus 空字符串。配置变动后在球桌空闲时重启 eagle-eye 用户服务。

管理页分别显示相机时间戳计算的采集 FPS、推理完成 FPS 及最近约 5 秒的均值。积压帧数包含在处理中的帧，峰值在每次推理完成时更新。OC3 取自板端瞬时过流事件计数器，显示相对开场的累计增量。telemetry.jsonl 记录场次心跳、传感器和媒体状态，health 中为本场 OC 增量，sensors 中为开机累计值。WebRTC 在接收端丢帧与相机采集缺口分开统计。详见[实测对照](../benchmarks/service-v1/README.md)。

### 比赛分析

开场默认启用分析旁路（config.json 的 analysis）。worker 不改推理输入和落点判定，只把原始信号写到会话目录：`results/analysis.jsonl` 记录置信度不低于 0.6 的逐帧球心轨迹、球台四角（按机位角度校正长轴）和 RTMO-S 人物关键点；`results/topdown.jpg` 是透视拉成矩形的最新球台俯视图。姿态采样复用视觉复核的推理会话，默认每 15 帧一次，与复核任务在单线程内串行，采样未完成时丢弃新采样；俯视图也在独立线程生成，都不会反压推理。

服务端实时把轨迹、落点和人体脚点投影到 2.74 m × 1.525 m 的归一化台面：
- 实时分析始终记录球心轨迹；直播画面默认只绘制落点标记，在 worker_env 设置 `EAGLE_OVERLAY_TRAIL=1` 时才由编码前叠加层同步绘制球心轨迹拖尾，落点标记仍按帧号绘制。
- 观看页新增俯视图与比赛分析面板：显示台面热力分区、当前球轨迹、本场落点、双方站位、击球位置、球速估算、回合数、平均/最长回合落点、左右半台落点，以及双方击球次数、反应时间、移动距离/移速、站距/屈膝/侧倾（肩宽倍数）。
- 回合按相邻落点间隔不超过 4 秒划分；落点分成左右半台 × 近网/中台/底线 × 左/中/右路共 18 区。球速、移动和击球点由台面投影估算，姿态来自低帧率采样，仅供训练参考。
- 收场时 `summary.json` 写入 `analysis` 摘要。想降负载可在 config.json 增大 `analysis.pose_every` / `analysis.topdown_every`，或把 `analysis.enabled` 设为 false 关闭整个分析旁路。

### 本地录像与云端上传

- 开场就绪后默认自动开始本地录像（`config.json` 的 `auto_record` 默认 true），管理页可随时“停止录像”/“开始录像”；通过 MediaMTX 本地 API（127.0.0.1:9997）为当前场次路径临时开启录制，复用现有 NVENC 540p/1.5 Mbps 流写盘，不新增编码。录像写入 `sessions/<场次号>/recording/<时间戳-%z>.mp4`，单段最长 4 小时，MediaMTX 保留 72 小时后按配置清理。停止录像或收场时自动关闭录制并移除临时路径配置。
- “上传云端”把该场次最新一段录像和 `results/analysis.jsonl`、`results/online.jsonl`（存在时）以 multipart 上传到 `POST <cloud.url>/api/jobs`，字段为 `video`、`analysis`、`online`、`stride`、`render_overlay`；有 `cloud.token` 时附带 `X-API-Key`。录像进行中禁止上传，请先停止录像；上传进度和结果在管理页状态中显示。
- config.json 的 `cloud` 默认值为 `{"url":"","token":"","stride":2,"render_overlay":false,"timeout":600}`。填入云端 `cloud_review` 服务地址（例如 `http://<云端IP>:8090`）和可选令牌后重启 eagle-eye 生效；令牌不要写入仓库。上传接口与 `cloud_review/README.md` 的 `POST /api/jobs` 一致。

### 网络和接口

| 入口 | 作用 |
| --- | --- |
| POST /api/login、/api/logout | JSON 密码登录，HttpOnly、SameSite=Strict 会话 Cookie |
| GET /api/status | 管理员状态，包含观看路径、设备指标、录像和上传状态 |
| GET /api/analysis | 管理员获取当前场次分析快照 |
| POST /api/recording/start、/api/recording/stop | session_id，开始或停止本场本地录像 |
| POST /api/upload | session_id，将本场最新录像和侧车文件上传云端 |
| POST /api/session/start | JSON 字段 minutes，整数分钟 |
| POST /api/session/extend | session_id 和 minutes，原场次续时 |
| POST /api/session/stop | session_id，防止旧页面结束新场次 |
| GET /api/events?since=序号、/api/events/sse | 登录后获取历史增量或订阅新增事件 |
| /v/本场随机码/ | 观看页，含相对路径 status、analysis、topdown.jpg、events、whep 和 HLS 资源 |

对局域网开放 TCP 8080 和 WebRTC ICE 的 UDP/TCP 8189。用本目录 mediamtx.yml 启动专用实例，RTMP 1935、HLS 8888、WHEP 8889、内部 API 9997 仅监听回环地址。禁用 RTSP、SRT 和 MoQ。不要同时运行默认开放端口的旧版 MediaMTX。观看请求先在 Web 服务校验本场随机码，过期返回 410。前端不依赖外部 CDN。

### 计时、监控与排障

- 使用单调时钟计时。视频与落点在编码前按同一帧号合成，不改推理输入。video_delay_ms 在 30 FPS 下换算为帧数，700 对应 21 帧。实际秒数随帧率变化。晚到的标记会记录偏差。SSE 用于事件和计数，重新连接时以 Last-Event-ID 续传。
- 采集缺口指相机相邻时间戳大于 50ms。编码丢帧指送往编码队列时因队列已满而丢弃的帧。两者都不能单独表示手机端画质。
- 启动超过 75 秒仍未就绪或运行中直播失效超过 15 秒会停止本场并显示原因。进程异常退出会立即释放场次。排障后重新开场。服务重启后不自动重开旧场。
- 场次目录在 `~/.local/share/eagle-eye/sessions/<场次号>/`。worker.log 保存进程输出，results/online.jsonl 保存原始落点，results/analysis.jsonl 保存轨迹/球台/姿态旁路记录，results/topdown.jpg 保存最新俯视图，recording/ 保存自动或手动开启的本地录像，health.json 保存最近一次心跳，summary.json 保存收场摘要（含 analysis 分析摘要）。默认自动录像，可通过 config.json 的 `auto_record: false` 关闭。需定期检查磁盘空间。
- 日志命令为 `journalctl --user -u eagle-eye -u eagle-media -n 80`。回退前先结束场次，再运行 `systemctl --user disable --now eagle-eye eagle-media`。旧版目录保留。

## 验收

在仓库根目录执行 `python -m unittest discover -s eagle_eye/tests`。下列命令将占用真实球桌和相机，只在预留的测试时间运行。脚本仅操作它创建的场次。

```bash
python eagle_eye/service/check_venue.py http://192.168.55.1:8080 --cycles 20
python eagle_eye/service/check_venue.py http://192.168.55.1:8080 --cycles 4 --minutes 120 --wait-for-expiry
```

第二条是 4 场各 120 分钟的累计 8 小时测试，场间会重启推理。现场还需实打测试及 iPhone、安卓、微信、不同网络和横竖屏验收。详见[板端测试记录](../benchmarks/service-v1/README.md)。

静态库使用 qrcode-generator 1.4.4（MIT）和 hls.js 1.6.13 light（Apache 2.0），文件及许可位于 static/lib。
