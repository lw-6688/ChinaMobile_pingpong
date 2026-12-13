# 单卡实例重建步骤（2026-12-09 验证）

基础镜像：Ubuntu 22.04 容器，`/opt/conda/envs/conda_env` 已有 Python 3.10.20、torch 2.1.2+cu118、numpy 1.26.4；实例只挂 1 张 RTX 4090（`/dev/nvidia4`）。

1. 上传并解压 `release-and-base.tgz` 到 `/root/pingpong-finals`（含 `release-r4/pingpang` 官方工程 + `public_data`）。
2. 运行 `bootstrap.sh`：把 onnxruntime-gpu/scipy/opencv/av 安装到 `env-py`，下载 TensorRT 8.6.1 的 4 个 deb 到 `trt-local`，apt 安装 ffmpeg。
3. **补充 libnvparsers8**（bootstrap 的 deb 列表漏了它，缺了会报 `libnvparsers.so.8: cannot open shared object file`）：

```bash
cd /root/pingpong-finals/trt-debs
curl -fLsS -o libnvparsers8.deb \
  "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/libnvparsers8_8.6.1.6-1+cuda11.8_amd64.deb"
dpkg-deb -x libnvparsers8.deb /root/pingpong-finals/trt-local
```

4. **cuDNN 8 走 torch 自带库**：系统只有 cuDNN 9，TensorRT 8.6 需要 cuDNN 8；`run_release.sh` 的 `LD_LIBRARY_PATH` 已包含
   `$env_base/lib/python3.10/site-packages/torch/lib`，不要去掉。
5. 单卡运行：把 V6 覆盖包覆盖到官方工程后，用 `experiments/nano_baseline/single_gpu.patch` 切换设备绑定（patch 对 V6 可应用，会有一个 1 行偏移）。预测与双卡执行路径逐字节一致（V4 执行路径已在 r3-epoch200 public 上验证）。
6. 运行命令一律加 `</dev/null`：本镜像上 ffmpeg 继承 TTY stdin 时会进入交互命令控制台，出现过整条流水线卡死。
7. 本实例 ffmpeg NVDEC 初始化失败（`CUDA_ERROR_NO_DEVICE`），解码走软件路径；速度按「软件解码 + 单卡推理」记录，官方评测环境需重测。
8. 首次运行会重建 TensorRT engine（约 3 分钟，引擎缓存在 `trt_cache/`）。

上面步骤对应的验证记录：`results/round6/`、`results/verified_v6.json`。
