set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import json
for p in [Path('/participant/run_all.sh'),Path('/participant/check_env.py'),Path('/participant/check_solution.py')]:
    if p.exists():print('FILE',str(p),'\n',p.read_text(encoding='utf-8'))
for root in ['pingpang','basketball']:
    print('CHECK_SCRIPTS',root,[str(p) for p in (Path('/participant')/root/'scripts').iterdir()])
PY
