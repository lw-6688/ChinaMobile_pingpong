set -euo pipefail
export PYTHONUTF8=1
if ! /opt/conda/envs/conda_env/bin/python3 -c 'import torch;assert torch.cuda.is_available();torch.zeros(1,device="cuda")'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round4_roi.txt
trap 'cp /participant/codex_pp/latest_before_round4_roi.txt /participant/codex_pp/latest_verified_run.txt' EXIT
CODEX_SOLUTION=round4_pp_table_roi.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round4_table_roi.txt
