set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import zipfile,hashlib,json,shutil,ast
root=Path('/participant')
for task in ['pingpang','basketball']:
 base=Path((root/'dual_eval'/f'latest_{task}_baseline.txt').read_text().strip())
 candidate=Path((root/'dual_eval'/f'latest_{task}_candidate.txt').read_text().strip())
 a=json.loads((base/'verified_scores.json').read_text());b=json.loads((candidate/'verified_scores.json').read_text())
 assert a['predictions_sha256']==b['predictions_sha256'],(task,'Predictions changed')
 assert b['estimated_total_100']>=a['estimated_total_100'] and b['performance']['infer_fps']>=50
 assert all(int(b['gpu_active_samples'].get(str(i),0))>0 for i in range(2))
with zipfile.ZipFile('/root/contest_staging/verified_patch.zip') as z:
 for name in z.namelist():
  if not name.startswith('participant/'):continue
  path=Path('/')/name
  assert hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256(z.read(name)).digest(),name
backup=root/'dual_eval'/'backup_round7_before_dual';assert not backup.exists()
for task in ['pingpang','basketball']:shutil.copytree(root/task/'participant',backup/task)
sources={
 root/'pingpang/participant/dual_ball_vote_detector.py':(root/'dual_pp/dual_ball_vote_detector.py').read_text(),
 root/'pingpang/participant/solution.py':(root/'dual_pp/solution.py').read_text(),
 root/'basketball/participant/single_gpu_solution.py':(root/'basketball/participant/solution.py').read_text(),
 root/'basketball/participant/half_reid_encoder.py':(root/'dual_bb/half_reid_encoder.py').read_text(),
 root/'basketball/participant/solution.py':(root/'dual_bb/solution.py').read_text().replace('from .current_solution import Solution as Current','from .single_gpu_solution import Solution as Current')}
for dest,text in sorted(sources.items(),key=lambda p:p[0].name=='solution.py'):
 ast.parse(text);temp=dest.with_suffix('.dual-stage');temp.write_text(text);temp.replace(dest)
print('SAME_TASK_DUAL_GPU_DEPLOYED_WITH_FROZEN_BACKUP',str(backup),flush=True)
PY
DUAL_TASK=pingpang DUAL_VARIANT=formal DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
DUAL_TASK=basketball DUAL_VARIANT=formal DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
DUAL_TASK=pingpang DUAL_VARIANT=repeat DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
DUAL_TASK=basketball DUAL_VARIANT=repeat DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
