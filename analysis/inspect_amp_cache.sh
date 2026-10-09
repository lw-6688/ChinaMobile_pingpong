set -euo pipefail
python3 - <<'PY'
from pathlib import Path
p=Path('/participant/codex_bb/training_tools/vendor/ultralytics/utils/checks.py')
t=p.read_text();start=t.index('def check_amp(');print(t[start:start+5200])
print('NEW_DETECTOR_LOG')
p=Path('/participant/codex_bb/train_player_v1/new_eval.log')
if p.exists():print(p.read_text(encoding='utf-8',errors='replace')[-1200:])
PY
