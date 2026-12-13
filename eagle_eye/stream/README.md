# 直播推流（P0）

板端把相机帧旁路到 NVENC，经 RTMP 送给同机 mediamtx，手机浏览器通过局域网观看。落点管线不受影响：队列满时只丢流帧，不反压推理。

## 板端准备

需要 JetPack 自带的 GStreamer 插件和 mediamtx：

```bash
gst-inspect-1.0 nvv4l2h264enc >/dev/null && echo encoder ok
# mediamtx 从官方 releases 下载 linux_arm64 版本，解压到任意目录
./mediamtx
```

mediamtx 默认监听 1935（RTMP）、8889（WebRTC）、8888（HLS），无需配置文件。

## 启动

```bash
export STREAM_RTMP=rtmp://127.0.0.1:1935/eagle
sudo -v
export INPUT_TRANSFORM=auto VISUAL_REVIEW=1 USB_IRQ_CPU=2 LOAD_STATS=1
READ_DEPTH=8 CAMERA_BUFFERS=6 CAMERA_SIZE=1080p \
    taskset -c 1-7 bash eagle_eye/scripts/run_adaptive.sh --maxn online-camera cached
```

默认 4 Mbps。可用 `STREAM_BITRATE` 调整，或用 `STREAM_PIPELINE` 覆盖整条 GStreamer 管线（占位符 `{width} {height} {fps} {bitrate} {url}`）。

## 手机验证

手机和板子连同一 WiFi（场馆路由器），浏览器打开：

- WebRTC：`http://<板子IP>:8889/eagle`
- HLS：`http://<板子IP>:8888/eagle/index.m3u8`（微信内打开用这个）

## 记录什么

`stats` 输出的 `stream` 字段：`offered`、`written`、`dropped`、`error`。P0 验收同时看原有指标：

- `camera.gaps` 不超过基线（≤1 次/3,600 帧）
- `stages.online_motion` 的 P95 不明显劣化
- 整板功耗、温度、`fps`

推流失败只会让 `stream.error` 非空，推理照常运行。长时测试后恢复 25W 模式。
