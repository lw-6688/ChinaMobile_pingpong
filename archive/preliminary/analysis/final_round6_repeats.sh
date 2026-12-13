set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
if ! "$PY" -c 'import torch;assert torch.cuda.is_available();torch.zeros(1,device="cuda")'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
ROUND2_SOLUTION=participant.solution:Solution ROUND2_POINTER=latest_round6_formal.txt bash /participant/codex_bb/run_round6_basketball.sh
ROUND2_SOLUTION=participant.solution:Solution ROUND2_POINTER=latest_round6_repeat.txt bash /participant/codex_bb/run_round6_basketball.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round6_final.txt
trap 'cp /participant/codex_pp/latest_before_round6_final.txt /participant/codex_pp/latest_verified_run.txt' ERR
CODEX_SOLUTION=participant.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round6_formal.txt
CODEX_SOLUTION=participant.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round6_repeat.txt
"$PY" - <<'PY'
from pathlib import Path
import json,hashlib
root=Path('/participant');record={}
for task,group,active in [('basketball','bb','latest_active_gpu.txt'),('pingpang','pp','latest_verified_run.txt')]:
 runs=[]
 for pointer in ['latest_round6_formal.txt','latest_round6_repeat.txt']:
  run=Path((root/f'codex_{group}'/pointer).read_text(encoding='utf-8').strip())
  s=json.loads((run/'run_status.json').read_text(encoding='utf-8'));score=json.loads((run/('verified_scores.json' if group=='bb' else 'score.json')).read_text(encoding='utf-8'))
  assert s['status']=='ok' and s['validation']['n_errors']==0
  precision=score['strict']['effect_score_75'] if group=='bb' else score['effect_score_75'];fps=s['performance']['infer_fps']
  runs.append({'run_dir':str(run),'fps':fps,'precision':precision,'total':precision+min(25,1+24*(max(1,fps)-1)/49),'predictions_sha256':hashlib.sha256((run/'predictions.jsonl').read_bytes()).hexdigest()})
 assert runs[0]['predictions_sha256']==runs[1]['predictions_sha256'],'Repeated predictions differ; investigate before finalizing'
 chosen=min(runs,key=lambda r:r['fps'])
 (root/f'codex_{group}/latest_round6_selected.txt').write_text(chosen['run_dir']+'\n',encoding='utf-8')
 (root/f'codex_{group}'/active).write_text(chosen['run_dir']+'\n',encoding='utf-8')
 record[task]={'complete_runs':runs,'predictions_identical':True,'representative_run':'slower of two complete formal repetitions','selected_run':chosen}
(root/'codex_bb/round6/final_repeats.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('ROUND6_FINAL_REPEAT_RESULTS',json.dumps(record,ensure_ascii=False),flush=True)
PY
