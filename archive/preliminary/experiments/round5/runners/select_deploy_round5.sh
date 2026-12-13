set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import hashlib,json,os,shutil,datetime
root=Path('/participant');old=json.loads((root/'codex_bb/artifacts/verified_round4.json').read_text(encoding='utf-8'))
for name,digest in old['files'].items():assert hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()==digest,'Current source changed: '+name
selections={}
for task,group,names in [('basketball','bb',['half2','half1','halfflip','gate99','gate98']),('pingpang','pp',['mean','geometric','calibrated'])]:
 prev=old['results'][task];precision=prev['score']['strict']['effect_score_75'] if group=='bb' else prev['score']['effect_score_75']
 choices=[{'name':'baseline','run_dir':prev['run_dir'],'precision':precision,'fps':prev['performance']['infer_fps'],'total':prev['estimated_total_100']}]
 for name in names:
  run=Path((root/f'codex_{group}/latest_round5_{name}.txt').read_text(encoding='utf-8').strip())
  status=json.loads((run/'run_status.json').read_text(encoding='utf-8'));score=json.loads((run/('verified_scores.json' if group=='bb' else 'score.json')).read_text(encoding='utf-8'))
  assert status['status']=='ok' and status['validation']['n_errors']==0
  precision=score['strict']['effect_score_75'] if group=='bb' else score['effect_score_75'];fps=status['performance']['infer_fps']
  choices.append({'name':name,'run_dir':str(run),'precision':precision,'fps':fps,'total':precision+min(25,1+24*(max(1,fps)-1)/49)})
 chosen=max(choices,key=lambda c:(c['total'],c['precision'],c['fps'],c['name']=='baseline'))
 active=root/task/'participant';backup=root/f'codex_{group}/backup/before_round5_20261009';assert not backup.exists()
 shutil.copytree(active,backup,ignore=shutil.ignore_patterns('__pycache__'))
 if chosen['name']!='baseline':
  trial=root/('round5_bb_'+chosen['name'] if group=='bb' else ('round5_pp_calibrated' if chosen['name']=='calibrated' else 'round5_pp_heat_'+chosen['name']))
  files=['half_reid_encoder.py','weights/reid_half.onnx','configs/sequence.json','solution.py'] if group=='bb' else (['heat_ensemble_ball_detector.py','configs/heat.json','solution.py'] if chosen['name']=='calibrated' else ['heat_ensemble_ball_detector.py','solution.py'])
  for name in files:
   temp=active/(name+'.stage');shutil.copy2(trial/name,temp);os.replace(temp,active/name)
  if group=='bb':
   # The current entry point only loads the new half model. Keep full precision in the backup/history.
   for name in ['weights/reid_large.onnx','precision_reid_encoder.py']:(active/name).unlink()
 selections[task]={'selected':chosen,'candidates':choices,'backup':str(backup)}
 print('ROUND5_COMBINED_SCORE_SELECTION',task,json.dumps(chosen),flush=True)
record={'selected_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'selection_rule':'complete precision plus measured speed; then precision and FPS; no per-video tuning','tasks':selections}
(root/'codex_bb/round5/deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
PY
