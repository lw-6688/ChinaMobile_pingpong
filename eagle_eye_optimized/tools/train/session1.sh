#!/usr/bin/env bash
# 第一个实例会话：一条命令跑完 诊断→训练→集成→复测，日志分别落 /tmp。
# 用法: bash session1.sh <pp_train_data 根目录> [epochs，默认30]
# 前提: participant 已解压到 /participant，tools/ 已复制到 /participant/tools
set -uo pipefail

DATA="${1:?用法: session1.sh <pp_train_data 根目录> [epochs]}"
EPOCHS="${2:-30}"
ROOT=/participant
PY="${PY:-python3}"

echo "############ [1/4] 基线诊断 ############"
cd "$ROOT"
DECODER=gpu bash tools/selftest.sh pingpang 2>&1 | tee /tmp/step1_baseline.log
echo

echo "############ [2/4] 构建索引 + 冒烟测试 ############"
cd "$ROOT/tools/train"
"$PY" pp_index.py --data "$DATA" --out train_index.jsonl || exit 1
"$PY" pp_train.py --data "$DATA" --index train_index.jsonl \
    --out ball_smoke.onnx --smoke || { echo "冒烟失败，见上"; exit 1; }
echo

echo "############ [3/4] 正式训练 (epochs=$EPOCHS) ############"
"$PY" pp_train.py --data "$DATA" --index train_index.jsonl \
    --out ball_new.onnx --epochs "$EPOCHS" --batch 16 --base 32 \
    2>&1 | tee /tmp/step3_train.log
[ -f ball_new.onnx ] || { echo "训练未产出 ball_new.onnx"; exit 1; }
echo

echo "############ [4/4] 集成 + 复测 ############"
bash integrate.sh ball_new.onnx
cd "$ROOT"
DECODER=gpu bash tools/selftest.sh pingpang 2>&1 | tee /tmp/step4_after.log
echo
echo "======================================================================"
echo "完成。请把这三段日志发我:"
echo "  /tmp/step1_baseline.log   (基线)"
echo "  /tmp/step3_train.log      (训练曲线)"
echo "  /tmp/step4_after.log      (换模型后)"
echo "======================================================================"
