set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import json,hashlib,shutil,datetime,os
root=Path('/participant/codex_bb');active=Path('/participant/basketball/participant');candidate=root/'player_scene_v2'
run=Path((root/'latest_player_scene_v2_gpu.txt').read_text().strip());score=json.loads((run/'verified_scores.json').read_text())
assert score['default']['effect_score_75']>34.417 and score['strict']['effect_score_75']>26.5
assert score['performance']['infer_fps']>=50
baseline=root/'gate_buffered'
for p in baseline.glob('*.py'):
    assert (active/p.name).read_bytes()==p.read_bytes(),'Formal source changed: '+p.name
for f in ['player.onnx','clf.onnx']:
    assert (active/'weights'/f).read_bytes()==(baseline/'weights'/f).read_bytes(),'Formal weights changed: '+f
backup=root/'backup/before_player_scene_v2_20261009';backup.mkdir(exist_ok=False)
for p in active.iterdir():
    if p.name=='__pycache__':continue
    if p.is_dir():shutil.copytree(p,backup/p.name)
    else:shutil.copy2(p,backup/p.name)
for sub in ['weights','configs']:
    target=active/sub;target.mkdir(exist_ok=True)
    for p in (candidate/sub).iterdir():
        if not p.is_file():continue
        temp=target/(p.name+'.codex-stage');shutil.copy2(p,temp);os.replace(temp,target/p.name)
for p in candidate.glob('*.py'):
    if p.name=='solution.py':continue
    temp=active/(p.name+'.codex-stage');shutil.copy2(p,temp);os.replace(temp,active/p.name)
p=candidate/'solution.py';temp=active/'solution.py.codex-stage';shutil.copy2(p,temp);os.replace(temp,active/'solution.py')
record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate':str(candidate),
        'verified_run':str(run),'backup':str(backup),'candidate_score':score,
        'sha256':{str(p.relative_to(active)):hashlib.sha256(p.read_bytes()).hexdigest() for p in active.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
(root/'artifacts/player_scene_v2_deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('DEPLOYED_VERIFIED_PLAYER_SCENE_V2',str(backup))
PY
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
CODEX_BB_VARIANT=active CODEX_BB_DECODER=gpu CODEX_BB_CACHE=/participant/codex_bb/train_player_v1/new_detector/trt_cache bash /participant/codex_bb/run_bb_eval.sh
