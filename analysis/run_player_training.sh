set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant/codex_bb/training_tools/vendor:/participant:/participant/basketball
export YOLO_AUTOINSTALL=false
export PYTHONUTF8=1
mkdir -p /participant/codex_bb/train_player_v1
cd /participant/codex_bb/train_player_v1
if ! nvidia-smi > /participant/codex_bb/train_player_v1/gpu_check.txt 2>&1; then
    bash /participant/codex_bb/restore_assigned_gpu.sh
fi
if [ ! -f /participant/codex_bb/train_player_v1/old_detector/metrics.json ]; then
    "$PY" /participant/codex_bb/eval_player_detector.py --model /participant/basketball/participant/weights/player.onnx --out /participant/codex_bb/train_player_v1/old_detector > /participant/codex_bb/train_player_v1/old_eval.log 2>&1
fi
tail -n 1 /participant/codex_bb/train_player_v1/old_eval.log
if ! nvidia-smi > /participant/codex_bb/train_player_v1/gpu_check.txt 2>&1; then
    bash /participant/codex_bb/restore_assigned_gpu.sh
fi
"$PY" /participant/codex_bb/train_player_v1.py > /participant/codex_bb/train_player_v1/train.log 2>&1
tail -n 6 /participant/codex_bb/train_player_v1/train.log
if ! nvidia-smi > /participant/codex_bb/train_player_v1/gpu_check.txt 2>&1; then
    bash /participant/codex_bb/restore_assigned_gpu.sh
fi
"$PY" /participant/codex_bb/eval_player_detector.py --model /participant/codex_bb/train_player_v1/player_v1.onnx --out /participant/codex_bb/train_player_v1/new_detector > /participant/codex_bb/train_player_v1/new_eval.log 2>&1
tail -n 1 /participant/codex_bb/train_player_v1/new_eval.log
"$PY" - <<'PY'
from pathlib import Path
import shutil
# Only the ONNX filename stem differs between analysis and participant; engine hash and shape are identical.
root=Path('/participant/codex_bb/train_player_v1/new_detector/trt_cache')
for p in root.rglob('player_v1-*.engine'):
    alias=p.with_name(p.name.replace('player_v1-','player-',1))
    shutil.copy2(p,alias)
    print('PARTICIPANT_ENGINE_CACHE_READY',str(alias))
PY
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
