# 本地服务层

无云依赖的场馆服务：管理页开场/计时/结束，手机浏览器看低延迟直播和落点叠加。所有进程都跑在 Orin NX 上。

```
手机浏览器 ──HTTP(8080)── 本地服务（会话、事件SSE、页面）
     └────WebRTC(8889)/HLS(8888)──── mediamtx ← RTMP ← NVENC ← 冻结推理管线
```

## 组件

| 文件 | 作用 |
| --- | --- |
| `server.py` | 标准库 HTTP 服务：`/view` 观看页、`/admin` 管理页、`/api/*` 接口、`/api/events/sse` 事件推送 |
| `session.sh` | 单场 worker：用第 30 轮冻结配置调用 `replay.py`，事件写到会话目录 |
| `config.json` | 端口、时长上限、码率、板端路径 |
| `static/` | 观看页和管理页，无外部依赖 |
| `eagle-eye.service` | systemd 模板 |

## 板端运行

先确认 mediamtx 在跑（见 [直播推流](../stream/README.md)），然后以 root 启动服务（需要切换功耗模式、绑 USB 中断和读取相机）。服务以 root 运行时必须固定 `HOME=/home/nvidia`，因为板端 `benchmark.py` 通过 `Path.home()` 找旧工程里的推理运行时：

```bash
sudo HOME=/home/nvidia python3 eagle_eye/service/server.py --config eagle_eye/service/config.json
```

打开 `http://<板子IP>:8080/admin` 开场，`http://<板子IP>:8080/view` 观看。二维码直接编码观看地址即可。

systemd 部署：把 `eagle-eye.service` 里的路径换成实际部署目录，`cp` 到 `/etc/systemd/system/` 后 `systemctl enable --now eagle-eye`。

## 会话与文件

每场在 `session_root/<日期-时间>/` 下生成 `worker.log`、`results/online.jsonl`。视频不落盘，由 mediamtx 实时分发；回放和录像属于下一期。

开场时服务会：读取并保存当前 `nvpmodel` 模式、存储并固定最高时钟、把 xHCI 中断绑到 `irq_cpu`，结束后恢复。中途停止或服务收到 SIGTERM 时也会恢复。

## 已验证

- 720p/540p NVENC 推流不影响落点推理：第 30 轮配置下 3,600 帧零采集缺口
- 本服务接口和会话流程的单元测试见 `eagle_eye/tests/test_service.py`

## 还没做

- 支付与二维码、会员体系
- 本地录像、回合剪辑、赛后分析
- 多设备/多场馆管理、OTA
- 管理页鉴权（当前仅限局域网使用）
