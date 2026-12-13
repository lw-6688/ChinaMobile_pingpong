set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import hashlib,json,os,shutil,datetime
root=Path('/participant');old=json.loads((root/'codex_bb/artifacts/verified_round3.json').read_text(encoding='utf-8'))
for name,digest in old['files'].items():
 assert hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()==digest,'Active files changed: '+name
trial=root/'round4_bb_resnet_gpu';run=Path((root/'codex_bb/latest_round4_gpu.txt').read_text(encoding='utf-8').strip())
status=json.loads((run/'run_status.json').read_text(encoding='utf-8'));score=json.loads((run/'verified_scores.json').read_text(encoding='utf-8'))
assert status['status']=='ok' and status['validation']['n_errors']==0 and score['strict']['estimated_total_100']>old['results']['basketball']['estimated_total_100']
active=root/'basketball/participant';backup=root/'codex_bb/backup/before_round4_20261009'
assert not backup.exists();shutil.copytree(active,backup,ignore=shutil.ignore_patterns('__pycache__'))
for name in ['weights/reid_large.onnx','precision_reid_encoder.py','configs/sequence.json','solution.py']:
 temp=active/(name+'.stage');shutil.copy2(trial/name,temp);os.replace(temp,active/name)
record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate':str(trial),'candidate_run':str(run),'backup':str(backup),'candidate_total_100':score['strict']['estimated_total_100'],'previous_total_100':old['results']['basketball']['estimated_total_100'],'candidate_score':score}
(root/'codex_bb/round4/deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('ROUND4_BASKETBALL_DEPLOYED',record['candidate_total_100'],flush=True)
PY
"$PY" /participant/basketball/integrity.py --verify
ROUND2_SOLUTION=participant.solution:Solution ROUND2_POINTER=latest_round4_formal.txt bash /participant/codex_bb/run_round4_basketball.sh
"$PY" - <<'PY'
from pathlib import Path
import json,shutil
root=Path('/participant/codex_bb');run=Path((root/'latest_round4_formal.txt').read_text(encoding='utf-8').strip());s=json.loads((run/'verified_scores.json').read_text(encoding='utf-8'))
assert s['strict']['estimated_total_100']>80.240
shutil.copy2(root/'latest_round4_formal.txt',root/'latest_active_gpu.txt')
print('ROUND4_FORMAL_GAIN_CONFIRMED',s['strict']['estimated_total_100'],flush=True)
PY
