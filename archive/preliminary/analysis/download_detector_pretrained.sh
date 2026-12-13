set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export PYTHONPATH=/participant/codex_bb/training_tools/vendor
export YOLO_AUTOINSTALL=false
mkdir -p /participant/codex_bb/train_player_v1
cd /participant/codex_bb/train_player_v1
"$PY" - <<'PY'
from ultralytics import YOLO
model=YOLO('yolo26n.pt')
print('PRETRAINED_DETECTOR_READY',len(model.model.names),model.model.names[0])
PY
