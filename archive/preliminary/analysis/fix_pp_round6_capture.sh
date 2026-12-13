set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import json,numpy as np
p=Path('/participant/round6_pp_capture/solution.py');s=p.read_text(encoding='utf-8')
s=s.replace("'table_boxes':self.table_boxes})","'table_boxes':self.table_boxes},default=lambda value:value.tolist())")
assert 'default=lambda' in s;p.write_text(s,encoding='utf-8')
assert json.loads(json.dumps({'table':np.zeros(4)},default=lambda value:value.tolist()))['table']==[0,0,0,0]
PY
if ! "$PY" -c 'import torch;assert torch.cuda.is_available();torch.zeros(1,device="cuda")'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round6_capture_retry.txt
trap 'cp /participant/codex_pp/latest_before_round6_capture_retry.txt /participant/codex_pp/latest_verified_run.txt' EXIT
CODEX_SOLUTION=round6_pp_capture.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round6_capture.txt
