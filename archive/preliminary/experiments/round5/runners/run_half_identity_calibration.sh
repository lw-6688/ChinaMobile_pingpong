set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant:/participant/basketball
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
/opt/conda/envs/conda_env/bin/python3 /participant/codex_bb/round5/calibrate_half_identity.py
