set -euo pipefail
export PYTHONUTF8=1
export PYTHONPATH=/participant:/participant/basketball
/opt/conda/envs/conda_env/bin/python3 /participant/codex_bb/round7/validate_robust_pool.py
for name in edges global; do
    ROUND2_SOLUTION=round7_bb_${name}.solution:Solution ROUND2_POINTER=latest_round7_${name}.txt bash /participant/codex_bb/run_round7_basketball.sh
done
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round7_candidates.txt
trap 'cp /participant/codex_pp/latest_before_round7_candidates.txt /participant/codex_pp/latest_verified_run.txt' EXIT
for name in rescue4 rescue5 axis_rescue4; do
    CODEX_SOLUTION=round7_pp_${name}.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
    cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round7_${name}.txt
done
