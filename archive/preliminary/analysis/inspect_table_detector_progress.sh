set -euo pipefail
python3 - <<'PY'
from pathlib import Path
p=Path('/participant/codex_pp/train_table_detector_v1/train.log')
if p.exists():print('TABLE_DETECTOR_PROGRESS','\n'.join(p.read_text(encoding='utf-8',errors='replace').replace('\r','\n').splitlines()[-6:]))
p=Path('/participant/codex_pp/train_table_detector_v1/runs/table_v1/results.csv')
if p.exists():print('TABLE_VALIDATION',p.read_text()[-1600:])
PY
/opt/conda/envs/conda_env/bin/python3 -m py_compile /participant/codex_pp_table/solution.py
