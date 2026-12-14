# 直播推流（P0）

以下只用于独立推流实验。场馆部署请用[本地服务 V1.0](../service/README.md)的受控媒体入口，不要另外启动默认配置的 MediaMTX。

板端把相机帧旁路到 NVENC，经 RTMP 送给同机 mediamtx，手机浏览器通过局域网观看。落点管线不受影响：队列满时只丢流帧，不反压推理。

## 板端准备

需要 JetPack 自带的 GStreamer 插件和 mediamtx：

```bash
gst-inspect-1.0 nvv4l2h264enc >/dev/null && echo encoder ok
# mediamtx 从官方 releases 下载 linux_arm64 版本，解压到任意目录
./mediamtx
```

mediamtx 默认监听 1935（RTMP）、8889（WebRTC/WHEP）、8888（HLS），无需配置文件。

## 启动

```bash
export STREAM_RTMP=rtmp://127.0.0.1:1935/eagle
sudo -v
export INPUT_TRANSFORM=auto VISUAL_REVIEW=1 USB_IRQ_CPU=2 LOAD_STATS=1
READ_DEPTH=8 CAMERA_BUFFERS=6 CAMERA_SIZE=1080p \
    taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-camera cached
```

默认 4 Mbps，可用 `STREAM_BITRATE` 调整，用 `STREAM_PIPELINE` 覆盖整条管线（占位符 `{width} {height} {fps} {bitrate} {url}`）。

设置 `STREAM_RTMP` 后脚本会自动做两件事：预加载 `libGLdispatch`（否则 OpenCV 迟加载 nvvidconv 会失败），并把编码线程绑到除 USB 中断核外的 CPU。可用 `STREAM_THREAD_CPUS` 手动覆盖。

## 手机验证

手机和板子连同一 WiFi（场馆路由器），浏览器打开：

- WebRTC：`http://<板子IP>:8889/eagle`
- HLS：`http://<板子IP>:8888/eagle/index.m3u8`（微信内打开用这个）

## P0 验证结果（12 月 13 日，Orin NX，MAXN 固定时钟）

| 场景 | 帧数 | 采集缺口 | 写出/丢帧 | 速度 | 功耗 | 温度 |
| --- | --- | --- | --- | --- | --- | --- |
| 空场相机 | 3,600 | 0 | 3,600 / 0 | 29.81 FPS | 18.59 W | 均 65.4°C |
| 0° 注入对打 4 遍 | 3,600 | 1（66.7 ms，与第 24/30 轮基线一致） | 3,600 / 0 | 29.78 FPS | 均 20.65 W，峰 22.65 W | 峰 68.5°C |

注入对打 144 条落点，采集时间戳至写出 P95 477.7 ms、最长 499.8 ms（第 30 轮无推流基线 P95 447 ms、最长 603 ms）。GPU 平均从 72.19% 升至 77.86%，CPU 平均从 16.56% 升至 20.49%。

未绑核时两次推流各出现 1 次 66.7 ms 缺口；`STREAM_THREAD_CPUS` 避开 USB 中断核后，空场三次（1,800+1,800+3,600 帧）均无缺口。证据见 [camera-stream](../../benchmarks/stream-results/camera-stream/timing.json) 和 [stress-stream](../../benchmarks/stream-results/stress-stream/timing.json)。

尚未验证 25W 模式下的长时会话、现场实打和手机端播放；以上均为 MAXN 固定时钟。

## 记录什么

`stats` 输出的 `stream` 字段：`offered`、`written`、`dropped`、`error`。同时看 `camera.gaps`、判定延迟、功耗温度。推流失败只会让 `stream.error` 非空，推理照常运行。测试结束脚本自动恢复 25W。
