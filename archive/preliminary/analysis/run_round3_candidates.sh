set -euo pipefail
export PYTHONUTF8=1
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round3_flip.txt
CODEX_SOLUTION=round3_pp_flip.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round3_flip.txt
cp /participant/codex_pp/latest_before_round3_flip.txt /participant/codex_pp/latest_verified_run.txt
ROUND2_SOLUTION=round3_bb_online2.solution:Solution ROUND2_POINTER=latest_round3_candidate.txt bash /participant/codex_bb/run_round3_basketball.sh
cp /participant/codex_bb/latest_round3_candidate.txt /participant/codex_bb/latest_round3_online2.txt
