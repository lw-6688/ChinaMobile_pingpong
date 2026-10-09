set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
PY=/opt/conda/envs/conda_env/bin/python3
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
"$PY" - <<'PY'
from pathlib import Path
import shutil
for task,pointer in [('pingpang','codex_pp/latest_verified_run.txt'),('basketball','codex_bb/latest_active_gpu.txt')]:
    run=Path((Path('/participant')/pointer).read_text(encoding='utf-8').strip())
    dst=Path('/participant')/task/'scripts/out_check_solution/trt_cache'
    shutil.copytree(run/'trt_cache',dst,dirs_exist_ok=True)
PY
for task in pingpang basketball; do
    PYTHONPATH=/participant/$task "$PY" /participant/$task/scripts/check_env.py
    PYTHONPATH=/participant/$task "$PY" /participant/$task/scripts/check_solution.py --input /participant/$task/public_data --solution participant.solution:Solution --decoder gpu
    "$PY" /participant/$task/integrity.py --verify
done
