set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 /participant/pingpang/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 /participant/basketball/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,hashlib,zipfile,datetime
root=Path('/participant');out=root/'dual_eval'/'release';out.mkdir(exist_ok=True)
report={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'round8_same_task_dual_gpu',
 'representative_run_rule':'slower of two complete formal repetitions','formal_repetitions':{},'results':{},'files':{},
 'submission_type':'participant code and weights patch; not a Docker image or platform submission'}
for task in ['pingpang','basketball']:
 runs=[]
 candidate=Path((root/'dual_eval'/f'latest_{task}_candidate.txt').read_text().strip())
 expected=json.loads((candidate/'verified_scores.json').read_text())['predictions_sha256']
 for variant in ['formal','repeat']:
  run=Path((root/'dual_eval'/f'latest_{task}_{variant}.txt').read_text().strip())
  score=json.loads((run/'verified_scores.json').read_text());status=json.loads((run/'run_status.json').read_text())
  assert score['predictions_sha256']==expected and status['solution_info']['gpu_execution'] and status['status']=='ok'
  assert status['validation']['n_errors']==0 and status['totals']['frames']==(2109 if task=='pingpang' else 1500)
  assert score['performance']['infer_fps']>=50
  runs.append(score)
 chosen=min(runs,key=lambda r:r['performance']['infer_fps'])
 report['formal_repetitions'][task]={'complete_runs':runs,'predictions_identical':True,'selected_run':chosen}
 status=json.loads((Path(chosen['output_dir'])/'run_status.json').read_text())
 report['results'][task]={'run_dir':chosen['output_dir'],'performance':chosen['performance'],'score':chosen['score'],
  'precision_score_75':chosen['precision_score_75'],'speed_score_25':chosen['speed_score_25'],
  'estimated_total_100':chosen['estimated_total_100'],'solution_info':status['solution_info']}
archive_path=out/'contest_participants_round8_20261010.zip'
with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for task in ['pingpang','basketball']:
  for p in sorted((root/task/'participant').rglob('*')):
   if not p.is_file() or '__pycache__' in p.parts or p.name=='.gitkeep':continue
   assert p.suffix in {'.py','.onnx','.json','.md'},str(p)
   name='participant/'+str(p.relative_to(root));report['files'][name]=hashlib.sha256(p.read_bytes()).hexdigest();z.write(p,name)
 z.writestr('manifest.json',json.dumps(report,ensure_ascii=False,indent=2))
with zipfile.ZipFile(archive_path) as z:assert z.testzip() is None
report['archive_sha256']=hashlib.sha256(archive_path.read_bytes()).hexdigest();report['archive_bytes']=archive_path.stat().st_size
(out/'verified_round8.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('ROUND8_RELEASE_FROZEN',str(archive_path),report['archive_bytes'],report['archive_sha256'],flush=True)
PY
