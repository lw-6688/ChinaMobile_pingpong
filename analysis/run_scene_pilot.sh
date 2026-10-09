set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
"$PY" /participant/codex_bb/train_scene_v3/train_scene_v3.py --epochs 8 --max-minutes 15
