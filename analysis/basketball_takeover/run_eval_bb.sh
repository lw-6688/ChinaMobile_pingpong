#!/usr/bin/env bash
# 篮球评测（basketball 负责人专用流程）
# 规则：每轮用全新输出目录；run.py 失败则停止，不读旧结果。
# 用法: bash /participant/tools/bb/run_eval_bb.sh <round_tag> [cache_src_dir]
set -uo pipefail

ROUND="${1:?用法: run_eval_bb.sh <round_tag> [cache_src_dir]}"
CACHE_SRC="${2:-}"
ROOT=/participant
OUT="$ROOT/tools/bb/out/$ROUND"
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH="/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

rm -rf "$OUT"
mkdir -p "$OUT"
if [ -n "$CACHE_SRC" ] && [ -d "$CACHE_SRC/trt_cache" ]; then
    cp -r "$CACHE_SRC/trt_cache" "$OUT/trt_cache"
    echo "[bb] reused trt cache from $CACHE_SRC"
fi
echo "[bb] round=$ROUND output=$OUT"

PYTHONPATH="$ROOT/basketball" "$PY" "$ROOT/basketball/run.py" \
    --input "$ROOT/basketball/public_data" --output "$OUT" \
    --solution participant.solution:Solution --decoder cpu --timeout-sec 7200
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "[bb] run.py 退出码 $rc —— 运行失败，停止评分（不读旧结果）"
    exit "$rc"
fi

"$PY" - "$OUT/run_status.json" <<'PYEOF' || { echo "[bb] run_status 非 ok —— 停止评分"; exit 1; }
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
sys.exit(0 if d.get("status") == "ok" else 1)
PYEOF

echo "[bb] === score ==="
"$PY" "$ROOT/tools/bb_eval.py" \
    --pred "$OUT/predictions.jsonl" \
    --manifest "$ROOT/basketball/public_data/manifest.json" \
    --gt "$ROOT/basketball/public_data/gt_public.jsonl"
echo "[bb] round=$ROUND done (output=$OUT)"
