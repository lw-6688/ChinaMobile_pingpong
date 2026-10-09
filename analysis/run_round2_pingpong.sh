set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import shutil
src=Path('/participant/pingpang/participant');dst=Path('/participant/round2_pp_short_reversal');dst.mkdir(exist_ok=True)
for p in src.glob('*.py'):shutil.copy2(p,dst/p.name)
for sub in ['weights','configs']:shutil.copytree(src/sub,dst/sub,dirs_exist_ok=True)
p=dst/'landing_events.py';source=p.read_text(encoding='utf-8')
old='before_x, after_x = velocity(left, 1), velocity(right, 1)'
new='before_x = velocity(pts[j-1:j+1], 1)\n        after_x = velocity(pts[j:j+2], 1)'
assert old in source;source=source.replace(old,new)
p.write_text(source,encoding='utf-8')
print('SHORT_HORIZONTAL_REVERSAL_HYPOTHESIS_READY',flush=True)
PY
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round2.txt
CODEX_SOLUTION=round2_pp_short_reversal.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round2_short_reversal.txt
cp /participant/codex_pp/latest_before_round2.txt /participant/codex_pp/latest_verified_run.txt
