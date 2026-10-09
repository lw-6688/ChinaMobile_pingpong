set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
mkdir -p /participant/codex_bb/train_reid_v1
if ! nvidia-smi > /participant/codex_bb/train_reid_v1/gpu_check.txt 2>&1; then
    bash /participant/codex_bb/restore_assigned_gpu.sh
fi
"$PY" /participant/codex_bb/train_reid_v1.py --epochs 6 --steps 400 --max-minutes 15 > /participant/codex_bb/train_reid_v1/train.log 2>&1
tail -n 10 /participant/codex_bb/train_reid_v1/train.log
