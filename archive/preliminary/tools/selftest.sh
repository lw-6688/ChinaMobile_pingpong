#!/usr/bin/env bash
# 本地自测一条龙：跑方案 -> 输出校验（框架自带）-> 精度评分（tools 评分器）
#
# 用法（在 participant/ 根目录或其任意子目录执行）:
#   tools/selftest.sh [pingpang|basketball|both]     # 默认 both
# 环境变量:
#   DECODER=cpu        # 无 GPU 时改用 CPU 解码（默认 gpu）
#   PY=python3         # 解释器
#
# 说明：run.py 自带 schema 校验；本脚本在其之上追加"精度分"评分（官方未公开，
# 为等价近似）。评测机口径以 gpu 为准。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/tools"
PY="${PY:-python3}"
DECODER="${DECODER:-gpu}"
OUT="$ROOT/out_selftest"
TASK="${1:-both}"

run_one() {
  local t="$1"
  echo ""
  echo "============================== [$t] 运行方案 =============================="
  PYTHONPATH="$ROOT/$t" "$PY" "$ROOT/$t/run.py" \
    --input "$ROOT/$t/public_data" --output "$OUT/$t" \
    --solution participant.solution:Solution --decoder "$DECODER" \
    || echo "[$t] run.py 退出码 $?（继续评分已产出的结果）"
  echo "============================== [$t] 精度评分 =============================="
  if [ "$t" = "pingpang" ]; then
    "$PY" "$TOOLS/pp_eval.py" \
      --pred "$OUT/$t/predictions.jsonl" \
      --manifest "$ROOT/$t/public_data/manifest.json" \
      --gt "$ROOT/$t/public_data/gt_public.jsonl"
  else
    "$PY" "$TOOLS/bb_eval.py" \
      --pred "$OUT/$t/predictions.jsonl" \
      --manifest "$ROOT/$t/public_data/manifest.json" \
      --gt "$ROOT/$t/public_data/gt_public.jsonl"
  fi
}

mkdir -p "$OUT"
case "$TASK" in
  both) run_one pingpang; run_one basketball ;;
  pingpang|basketball) run_one "$TASK" ;;
  *) echo "用法: $0 [pingpang|basketball|both]" >&2; exit 2 ;;
esac
echo ""
echo "结果目录: $OUT/<task>/{predictions.jsonl,run_status.json,run.log}"
