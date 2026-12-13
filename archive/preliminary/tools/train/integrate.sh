#!/usr/bin/env bash
# 把训练好的检测器集成回参赛者代码区（自动备份原权重）。
# 用法: bash integrate.sh <ball_new.onnx>
#   /participant/tools/train/integrate.sh /participant/tools/train/ball_new.onnx
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # /participant
MODEL="${1:?用法: integrate.sh <ball_new.onnx>}"
PP="$ROOT/pingpang/participant"

[ -f "$MODEL" ] || { echo "找不到模型: $MODEL" >&2; exit 1; }

# 备份官方参考权重（只备份一次，避免覆盖成新模型）
if [ ! -f "$PP/weights/ball_ref.onnx.bak" ]; then
    cp "$PP/weights/ball.onnx" "$PP/weights/ball_ref.onnx.bak"
    echo "已备份官方权重 -> weights/ball_ref.onnx.bak"
fi

cp "$MODEL" "$PP/weights/ball.onnx"
cp "$ROOT/tools/integrate/ball_detector.py" "$PP/ball_detector.py"
cp "$ROOT/tools/integrate/solution.py"     "$PP/solution.py"

echo "集成完成。"
echo "回滚方法: cp $PP/weights/ball_ref.onnx.bak $PP/weights/ball.onnx （并恢复原 ball_detector.py/solution.py）"
echo "自测: bash $ROOT/tools/selftest.sh pingpang"
