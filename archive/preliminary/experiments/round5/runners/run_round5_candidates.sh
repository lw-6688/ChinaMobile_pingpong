set -euo pipefail
export PYTHONUTF8=1
ROUND2_SOLUTION=round5_bb_half2.solution:Solution ROUND2_POINTER=latest_round5_half2.txt bash /participant/codex_bb/run_round5_basketball.sh
ROUND2_SOLUTION=round5_bb_half1.solution:Solution ROUND2_POINTER=latest_round5_half1.txt bash /participant/codex_bb/run_round5_basketball.sh
ROUND2_SOLUTION=round5_bb_halfflip.solution:Solution ROUND2_POINTER=latest_round5_halfflip.txt bash /participant/codex_bb/run_round5_basketball.sh
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant:/participant/pingpang
/opt/conda/envs/conda_env/bin/python3 /participant/codex_pp/round5/validate_heat_ensemble.py
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round5.txt
trap 'cp /participant/codex_pp/latest_before_round5.txt /participant/codex_pp/latest_verified_run.txt' EXIT
CODEX_SOLUTION=round5_pp_heat_mean.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round5_mean.txt
CODEX_SOLUTION=round5_pp_heat_geometric.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round5_geometric.txt
