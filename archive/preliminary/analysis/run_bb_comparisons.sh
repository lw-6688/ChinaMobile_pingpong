set -euo pipefail
for variant in reference kalman opencode_v2 gate_fast; do
  CODEX_BB_VARIANT="$variant" bash /participant/codex_bb/run_bb_eval.sh
done
