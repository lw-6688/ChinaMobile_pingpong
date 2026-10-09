set -euo pipefail
export PYTHONUTF8=1
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_gap_fill.txt
CODEX_SOLUTION=round2_pp_gap_fill.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round2_gap_fill.txt
cp /participant/codex_pp/latest_before_gap_fill.txt /participant/codex_pp/latest_verified_run.txt
