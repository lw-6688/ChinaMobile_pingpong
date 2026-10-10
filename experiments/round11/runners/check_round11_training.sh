set -euo pipefail
STAGE=/participant/small_changes_round11
if [ -f "$STAGE/training.log" ]; then tail -n 9 "$STAGE/training.log"; fi
if [ -f "$STAGE/training.pid" ]; then ps -p "$(cat "$STAGE/training.pid")" -o pid,etime,args || true; fi
if [ -f "$STAGE/training_report.json" ]; then
    /opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json
r=json.loads(Path('/participant/small_changes_round11/training_report.json').read_text())
for step,c in r['candidates'].items():
    print('SOURCE_RESULT',step,c['source_validation'],c['eligible_for_full_evaluation'],c['max_cumulative_relative_tensor_drift'])
PY
fi
