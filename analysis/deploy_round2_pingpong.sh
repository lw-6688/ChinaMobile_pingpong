set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import json,hashlib,shutil,os,datetime
root=Path('/participant/codex_pp');active=Path('/participant/pingpang/participant');candidate=Path('/participant/round2_pp_gap_fill')
run=Path((root/'latest_round2_gap_fill.txt').read_text(encoding='utf-8').strip())
score=json.loads((run/'score.json').read_text(encoding='utf-8'))
status=json.loads((run/'run_status.json').read_text(encoding='utf-8'))
assert score['effect_score_75']>62.033 and status['status']=='ok' and status['validation']['n_errors']==0
baseline=json.loads(Path('/participant/codex_bb/artifacts/verified_training_round.json').read_text(encoding='utf-8'))
for name,digest in baseline['files'].items():
    prefix='participant/pingpang/participant/'
    if name.startswith(prefix):assert hashlib.sha256((active/name[len(prefix):]).read_bytes()).hexdigest()==digest,'Active source changed: '+name
backup=root/'backup/before_gap_fill_20261009';backup.mkdir(exist_ok=False)
for p in active.iterdir():
    if p.name=='__pycache__':continue
    if p.is_dir():shutil.copytree(p,backup/p.name)
    else:shutil.copy2(p,backup/p.name)
for name in ['ball_vote_detector.py','solution.py']:
    temp=active/(name+'.stage');shutil.copy2(candidate/name,temp);os.replace(temp,active/name)
record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate':str(candidate),'candidate_run':str(run),'backup':str(backup),'candidate_score':score,
 'sha256':{str(p.relative_to(active)):hashlib.sha256(p.read_bytes()).hexdigest() for p in active.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
(root/'round2/gap_fill_deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('DEPLOYED_RELIABLE_MIDDLE_GAP_FILL',str(backup),flush=True)
PY
"$PY" /participant/pingpang/integrity.py --verify
"$PY" /participant/basketball/integrity.py --verify
