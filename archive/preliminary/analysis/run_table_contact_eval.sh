set -euo pipefail
export PYTHONUTF8=1
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
# Preserve the last verified formal run; the general PP evaluator records candidates separately only by run path.
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_formal_before_table.txt
CODEX_SOLUTION=codex_pp_table.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_table_candidate.txt
cp /participant/codex_pp/latest_formal_before_table.txt /participant/codex_pp/latest_verified_run.txt
