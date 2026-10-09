set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import json,hashlib,shutil,datetime,os
root=Path('/participant/codex_pp');active=Path('/participant/pingpang/participant');candidate=Path('/participant/codex_pp_table_v2')
run=Path((root/'latest_table_candidate_v2.txt').read_text(encoding='utf-8').strip())
score=json.loads((run/'score.json').read_text(encoding='utf-8'));status=json.loads((run/'run_status.json').read_text(encoding='utf-8'))
assert score['effect_score_75_exact']>58.253 and score['overall']['tp']>=78
assert status['status']=='ok' and status['performance']['infer_fps']>=50 and status['validation']['n_errors']==0
assert len(status['videos'])==15 and status['totals']['frames']==2109
assert (candidate/'landing_events.py').read_bytes()==(active/'landing_events.py').read_bytes(),'Event logic must remain unchanged'
baseline=json.loads(Path('/participant/codex_bb/artifacts/verified_takeover.json').read_text(encoding='utf-8'))
for path,digest in baseline['files'].items():
    prefix='participant/pingpang/participant/'
    if path.startswith(prefix):
        current=active/path[len(prefix):]
        assert hashlib.sha256(current.read_bytes()).hexdigest()==digest,'Active source changed: '+path
backup=root/'backup/before_table_filter_20261009';backup.mkdir(exist_ok=False)
for p in active.iterdir():
    if p.name=='__pycache__':continue
    if p.is_dir():shutil.copytree(p,backup/p.name)
    else:shutil.copy2(p,backup/p.name)
for sub in ['weights','configs']:
    target=active/sub;target.mkdir(exist_ok=True)
    for p in (candidate/sub).iterdir():
        if p.is_file():
            temp=target/(p.name+'.codex-stage');shutil.copy2(p,temp);os.replace(temp,target/p.name)
for p in candidate.glob('*.py'):
    if p.name=='solution.py':continue
    temp=active/(p.name+'.codex-stage');shutil.copy2(p,temp);os.replace(temp,active/p.name)
temp=active/'solution.py.codex-stage';shutil.copy2(candidate/'solution.py',temp);os.replace(temp,active/'solution.py')
record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate':str(candidate),'verified_run':str(run),'backup':str(backup),'candidate_score':score,
        'sha256':{str(p.relative_to(active)):hashlib.sha256(p.read_bytes()).hexdigest() for p in active.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
(root/'table_v2_deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('DEPLOYED_VERIFIED_TABLE_FILTER_V2',str(backup),flush=True)
PY
"$PY" /participant/pingpang/integrity.py --verify
"$PY" /participant/basketball/integrity.py --verify
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
CODEX_SOLUTION=participant.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
