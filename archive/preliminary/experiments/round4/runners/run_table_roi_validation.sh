set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant:/participant/pingpang
PY=/opt/conda/envs/conda_env/bin/python3
if ! "$PY" -c 'import torch;assert torch.cuda.is_available();assert torch.ones(8,device="cuda").sum().item()==8'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
"$PY" /participant/codex_pp/round4/validate_table_roi_ball.py
