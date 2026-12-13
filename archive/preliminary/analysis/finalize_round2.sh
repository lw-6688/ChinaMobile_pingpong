set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import json,hashlib,shutil,os
root=Path('/participant/codex_bb');active=Path('/participant/basketball/participant')
previous=json.loads((root/'round2/sequence_deployment.json').read_text(encoding='utf-8'))
for name,digest in previous['sha256'].items():
    assert hashlib.sha256((active/name).read_bytes()).hexdigest()==digest,'Active sequence source changed: '+name
run=Path((root/'latest_round2_dense.txt').read_text(encoding='utf-8').strip())
score=json.loads((run/'verified_scores.json').read_text(encoding='utf-8'))
assert score['strict']['estimated_total_100']>previous['candidate_score']['strict']['estimated_total_100']
backup=root/'backup/before_dense_sequence_20261009';shutil.copytree(active,backup,ignore=shutil.ignore_patterns('__pycache__'))
temp=active/'solution.py.stage';shutil.copy2('/participant/round2_bb_dense/solution.py',temp);os.replace(temp,active/'solution.py')
record={'candidate':'/participant/round2_bb_dense','candidate_run':str(run),'backup':str(backup),'candidate_score':score,
 'sha256':{str(p.relative_to(active)):hashlib.sha256(p.read_bytes()).hexdigest() for p in active.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
(root/'round2/dense_deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('DENSE_SEQUENCE_SELECTED_BY_COMBINED_SCORE',score['strict']['estimated_total_100'],flush=True)
PY
ROUND2_SOLUTION=participant.solution:Solution ROUND2_POINTER=latest_round2_formal.txt bash /participant/codex_bb/run_round2_basketball.sh
cp /participant/codex_bb/latest_round2_formal.txt /participant/codex_bb/latest_active_gpu.txt
CODEX_SOLUTION=participant.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round2_formal.txt
"$PY" /participant/pingpang/integrity.py --verify
"$PY" /participant/basketball/integrity.py --verify
