set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import json,hashlib,shutil,os,datetime
root=Path('/participant/codex_bb');active=Path('/participant/basketball/participant');candidate=Path('/participant/round2_bb_joint')
run=Path((root/'latest_round2_joint.txt').read_text(encoding='utf-8').strip());score=json.loads((run/'verified_scores.json').read_text(encoding='utf-8'))
assert score['strict']['estimated_total_100']>70.986 and score['performance']['infer_fps']>50
baseline=json.loads((root/'artifacts/verified_training_round.json').read_text(encoding='utf-8'))
for name,digest in baseline['files'].items():
    prefix='participant/basketball/participant/'
    if name.startswith(prefix):assert hashlib.sha256((active/name[len(prefix):]).read_bytes()).hexdigest()==digest,'Active model or source changed: '+name
backup=root/'backup/before_sequence_tracking_20261009';backup.mkdir(exist_ok=False)
for p in active.iterdir():
    if p.name=='__pycache__':continue
    if p.is_dir():shutil.copytree(p,backup/p.name)
    else:shutil.copy2(p,backup/p.name)
for sub in ['weights','configs']:
    (active/sub).mkdir(exist_ok=True)
    for p in (candidate/sub).iterdir():
        if p.is_file():
            temp=active/sub/(p.name+'.codex-stage');shutil.copy2(p,temp);os.replace(temp,active/sub/p.name)
for p in candidate.glob('*.py'):
    if p.name=='solution.py':continue
    temp=active/(p.name+'.codex-stage');shutil.copy2(p,temp);os.replace(temp,active/p.name)
temp=active/'solution.py.codex-stage';shutil.copy2(candidate/'solution.py',temp);os.replace(temp,active/'solution.py')
record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate':str(candidate),'candidate_run':str(run),'backup':str(backup),'candidate_score':score,
 'sha256':{str(p.relative_to(active)):hashlib.sha256(p.read_bytes()).hexdigest() for p in active.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
(root/'round2/sequence_deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('DEPLOYED_COMPLETE_VIDEO_SEQUENCE_TRACKING',str(backup),flush=True)
PY
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
