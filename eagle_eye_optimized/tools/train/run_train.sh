#!/usr/bin/env bash
# 乒乓球检测器训练一键脚本
# 用法: bash run_train.sh <pp_train_data 根目录> [epochs，默认40]
set -uo pipefail
DATA="${1:?用法: run_train.sh <pp_train_data 根目录> [epochs]}"
EPOCHS="${2:-40}"
PY="${PY:-python3}"
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "=== [1/3] 构建索引 ==="
"$PY" pp_index.py --data "$DATA" --out train_index.jsonl || exit 1

echo "=== [2/3] 冒烟测试（验证环境/代码，不追求效果）==="
"$PY" pp_train.py --data "$DATA" --index train_index.jsonl \
    --out ball_smoke.onnx --smoke || exit 1

echo "=== [3/3] 正式训练（epochs=$EPOCHS）==="
"$PY" pp_train.py --data "$DATA" --index train_index.jsonl \
    --out ball_new.onnx --epochs "$EPOCHS" --batch 16 --base 32 || exit 1

echo ""
echo "完成。模型: $(pwd)/ball_new.onnx"
echo "下一步: 把它复制到 pingpang/participant/weights/ball.onnx，"
echo "        并用 tools/integrate/ 的两个文件覆盖 participant 代码区，然后:"
echo "        bash /participant/tools/selftest.sh pingpang"
