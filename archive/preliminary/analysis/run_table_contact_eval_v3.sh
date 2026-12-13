set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import shutil
source=Path('/participant/codex_pp_table_v2');dst=Path('/participant/codex_pp_table_v3');dst.mkdir(exist_ok=True)
for p in source.glob('*.py'):shutil.copy2(p,dst/p.name)
for sub in ['weights','configs']:
    (dst/sub).mkdir(exist_ok=True)
    for p in (source/sub).iterdir():
        if p.is_file():shutil.copy2(p,dst/sub/p.name)
p=dst/'landing_events.py';text=p.read_text(encoding='utf-8')
text=text.replace('"racket_reversal_speed": 3.0,','"racket_reversal_speed": 3.0,\n    "reject_horizontal_reversal": False,')
text=text.replace('if before_x * after_x < 0 and min(abs(before_x), abs(after_x)) > p["racket_reversal_speed"]:',
                  'if p["reject_horizontal_reversal"] and before_x * after_x < 0 and min(abs(before_x), abs(after_x)) > p["racket_reversal_speed"]:')
p.write_text(text,encoding='utf-8')
print('TABLE_GATED_PROJECTED_REVERSAL_HYPOTHESIS_READY')
PY
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_formal_before_table_v3.txt
CODEX_SOLUTION=codex_pp_table_v3.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_table_candidate_v3.txt
cp /participant/codex_pp/latest_formal_before_table_v3.txt /participant/codex_pp/latest_verified_run.txt
