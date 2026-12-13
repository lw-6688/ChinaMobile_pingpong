set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant:/participant/basketball
if ! /opt/conda/envs/conda_env/bin/python3 -c 'import torch;assert torch.cuda.is_available();torch.zeros(1,device="cuda")'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
/opt/conda/envs/conda_env/bin/python3 /participant/codex_bb/round5/calibrate_scene_gate99.py
ROUND2_SOLUTION=round5_bb_gate99.solution:Solution ROUND2_POINTER=latest_round5_gate99.txt bash /participant/codex_bb/run_round5_basketball.sh
export PYTHONPATH=/participant:/participant/pingpang
/opt/conda/envs/conda_env/bin/python3 /participant/codex_pp/round5/calibrate_heat_threshold.py
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round5_calibrated.txt
trap 'cp /participant/codex_pp/latest_before_round5_calibrated.txt /participant/codex_pp/latest_verified_run.txt' EXIT
CODEX_SOLUTION=round5_pp_calibrated.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round5_calibrated.txt
