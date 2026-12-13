# 鹰眼 · Orin NX

[答辩摘要](../docs/defense/README.md) · [逐轮结果](benchmarks/README.md) · [相机诊断](camera/) · [回放入口](src/replay.py)

## 板端启动

保留 `src/` 和 `scripts/` 的相对位置。在板上已有的 benchmark 环境中，从仓库根目录运行以下命令。默认读取 `~/board-tests/net-review-84dca69` 下的 benchmark.py、官方框架、模型、引擎和素材，可通过 `EAGLE_BOARD_DIR` 指定其他目录。还需配置板端 Python 依赖。

```bash
bash eagle_eye/scripts/run_adaptive.sh online-public
INPUT_TRANSFORM=auto VISUAL_REVIEW=1 bash eagle_eye/scripts/run_adaptive.sh online-validation
```

默认使用原图。复现第 20 轮的时钟设置和 CPU 绑定见[实验记录](benchmarks/README.md)。旧板端平铺部署可把 [src](src/) 内全部 Python 文件与 [run_adaptive.sh](scripts/run_adaptive.sh) 放在同一目录。

## 本地检查

从仓库根目录执行 `python -m unittest discover -s eagle_eye/tests`。测试使用决赛源码与初赛归档中的官方 `core` 类型。保留两处目录。评分和分析脚本位于 [scripts](scripts/)，原始输出和评分结果位于 [benchmarks](benchmarks/)。
