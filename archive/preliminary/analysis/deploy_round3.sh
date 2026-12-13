set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import datetime,hashlib,json,os,shutil
root=Path('/participant');old=json.loads((root/'codex_bb/artifacts/verified_round2.json').read_text(encoding='utf-8'))
for name,digest in old['files'].items():
 assert hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()==digest,'Active code changed: '+name
for task,group,candidate,pointer,files in [
 ('basketball','bb','round3_bb_scene_flip','latest_round3_scene_flip.txt',['online_appearance_tracker.py','sequence_tracker.py','configs/sequence.json','solution.py']),
 ('pingpang','pp','round3_pp_flip','latest_round3_flip.txt',['flip_ball_vote_detector.py','solution.py'])]:
 active=root/task/'participant';trial=root/candidate
 run=Path((root/f'codex_{group}'/pointer).read_text(encoding='utf-8').strip())
 status=json.loads((run/'run_status.json').read_text(encoding='utf-8'));assert status['status']=='ok' and status['validation']['n_errors']==0
 score=json.loads((run/('verified_scores.json' if group=='bb' else 'score.json')).read_text(encoding='utf-8'))
 total=score['strict']['estimated_total_100'] if group=='bb' else score['effect_score_75']+min(25,1+24*(status['performance']['infer_fps']-1)/49)
 previous=old['results'][task]['score']['strict']['estimated_total_100'] if group=='bb' else old['results'][task]['score']['effect_score_75']+25
 assert total>previous
 backup=root/f'codex_{group}/backup/before_round3_20261009'
 shutil.copytree(active,backup,ignore=shutil.ignore_patterns('__pycache__'))
 for name in files:
  temp=active/(name+'.stage');shutil.copy2(trial/name,temp);os.replace(temp,active/name)
 record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate':str(trial),'candidate_run':str(run),'backup':str(backup),'candidate_total_100':total,'previous_total_100':previous,'candidate_score':score,
  'sha256':{str(p.relative_to(active)):hashlib.sha256(p.read_bytes()).hexdigest() for p in active.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
 (root/f'codex_{group}/round3/deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
 print('ROUND3_DEPLOYED_BY_COMBINED_SCORE',task,total,flush=True)
PY
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
ROUND2_SOLUTION=participant.solution:Solution ROUND2_POINTER=latest_round3_formal.txt bash /participant/codex_bb/run_round3_basketball.sh
cp /participant/codex_bb/latest_round3_formal.txt /participant/codex_bb/latest_active_gpu.txt
CODEX_SOLUTION=participant.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round3_formal.txt
