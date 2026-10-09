set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONUTF8=1
mkdir -p /participant/codex_bb/train_reid_v2
if [ ! -f /participant/codex_bb/train_reid_v2/last.pt ]; then
    for f in last.pt best.pt baseline.json history.jsonl data_info.json; do
        cp /participant/codex_bb/train_reid_v1/"$f" /participant/codex_bb/train_reid_v2/"$f"
    done
fi
if ! nvidia-smi > /participant/codex_bb/train_reid_v2/gpu_check.txt 2>&1; then
    bash /participant/codex_bb/restore_assigned_gpu.sh
fi
"$PY" /participant/codex_bb/train_reid_v1.py --root /participant/codex_bb/train_reid_v2 --epochs 18 --steps 400 --max-minutes 5 > /participant/codex_bb/train_reid_v2/train.log 2>&1
tail -n 4 /participant/codex_bb/train_reid_v2/train.log
