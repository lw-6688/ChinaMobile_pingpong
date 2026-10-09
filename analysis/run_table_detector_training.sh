set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export PYTHONPATH=/participant/codex_bb/training_tools/vendor
export PYTHONUTF8=1
export YOLO_AUTOINSTALL=false
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
mkdir -p /participant/codex_pp/train_table_detector_v1
cd /participant/codex_pp/train_table_detector_v1
if ! nvidia-smi > gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
"$PY" /participant/codex_pp/train_table_detector.py > train.log 2>&1
tail -n 4 train.log
