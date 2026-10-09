set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export PYTHONUTF8=1
export PYTHONPATH=/participant:/participant/basketball
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
"$PY" /participant/codex_bb/eval_player_detector.py --model /participant/codex_bb/train_player_v1/player_v1.onnx --out /participant/codex_bb/train_player_v1/new_detector > /participant/codex_bb/train_player_v1/calibration.log 2>&1
"$PY" - <<'PY'
from pathlib import Path
import json
p=Path('/participant/codex_bb/train_player_v1/new_detector/metrics.json');m=json.loads(p.read_text())
print('DETECTOR_OPERATING_POINTS',m['operating_candidates'])
print('CALIBRATED_CONFIDENCE',m['calibrated_confidence'])
PY
