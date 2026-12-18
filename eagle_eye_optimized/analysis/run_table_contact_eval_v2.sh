set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import shutil
source=Path('/participant/codex_pp_table');dst=Path('/participant/codex_pp_table_v2');dst.mkdir(exist_ok=True)
for p in source.glob('*.py'):shutil.copy2(p,dst/p.name)
for sub in ['weights','configs']:
    (dst/sub).mkdir(exist_ok=True)
    for p in (source/sub).iterdir():
        if p.is_file():shutil.copy2(p,dst/sub/p.name)
p=dst/'solution.py';text=p.read_text(encoding='utf-8')
text=text.replace('max(50., self.table_margin*w), max(50., self.table_margin*h)','50. + self.table_margin*w, 50. + self.table_margin*h')
p.write_text(text,encoding='utf-8')
print('TABLE_EDGE_ERROR_PLUS_BALL_POSITION_TOLERANCE_CANDIDATE_READY')
PY
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_formal_before_table_v2.txt
CODEX_SOLUTION=codex_pp_table_v2.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_table_candidate_v2.txt
cp /participant/codex_pp/latest_formal_before_table_v2.txt /participant/codex_pp/latest_verified_run.txt
