set -euo pipefail
WORK=/participant/codex_pp
mkdir -p "$WORK/weights" "$WORK/runs" "$WORK/backup"
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import hashlib, shutil
root=Path('/participant/codex_pp')
original=Path('/participant/pingpang/participant/weights/ball_ref.onnx.bak')
expected='85e496496855'
if not original.exists() or hashlib.md5(original.read_bytes()).hexdigest()[:12] != expected:
    raise RuntimeError('Official model backup is missing or has an unexpected hash')
target=root/'weights/ball.onnx'
if not target.exists() or hashlib.md5(target.read_bytes()).hexdigest()[:12] != expected:
    shutil.copy2(original,target)
backup=root/'backup/reference_45_80'
if not backup.exists():
    shutil.copytree('/participant/pingpang/participant',backup)
print('OFFICIAL_MODEL_VERIFIED',expected,flush=True)
print('REFERENCE_SNAPSHOT',backup,flush=True)
PY
"$PY" -m py_compile "$WORK/solution.py" "$WORK/landing_events.py" "$WORK/ball_detector.py" "$WORK/base_solution.py"
PYTHONPATH=/participant:/participant/pingpang "$PY" - <<'PY'
from codex_pp.solution import Solution
from codex_pp.ball_detector import IN_H,IN_W
from codex_pp.landing_events import detect_events
assert (IN_H,IN_W)==(288,512)
samples=[(i,i*20.,y,.99) for i,y in enumerate([0.,30.,60.,66.,72.,90.])]
assert detect_events(samples)[0][0]==2
print('PACKAGE_IMPORT_AND_EVENT_CHECK_OK')
PY
