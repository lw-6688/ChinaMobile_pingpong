set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import shutil
root=Path('/participant/codex_bb');new=root/'train_player_v1/player_v1.onnx'
assert new.exists() and (root/'train_player_v1/new_detector/metrics.json').exists()
for name in ['player_v1','player_reid_v2','player_reid_v3']:
    shutil.copy2(new,root/name/'weights/player.onnx')
    print('FINE_TUNED_DETECTOR_INSTALLED_IN_CANDIDATE',name)
PY
for variant in player_v1 player_reid_v2 player_reid_v3; do
    if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then
        bash /participant/codex_bb/restore_assigned_gpu.sh
    fi
    CODEX_BB_VARIANT="$variant" CODEX_BB_DECODER=gpu CODEX_BB_CACHE=/participant/codex_bb/train_player_v1/new_detector/trt_cache bash /participant/codex_bb/run_bb_eval.sh
done
