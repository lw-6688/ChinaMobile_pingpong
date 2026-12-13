set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,hashlib,shutil
root=Path('/participant');stage=root/'small_changes_round10'
incumbent=json.loads((root/'dual_eval/release/verified_round8.json').read_text())
for name,digest in incumbent['files'].items():
 assert hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()==digest,name
candidate=Path((stage/'r10_bb_scene_finetune_run.txt').read_text().strip());score=json.loads((candidate/'verified_scores.json').read_text())
assert score['estimated_total_100']>incumbent['results']['basketball']['estimated_total_100']
backup=stage/'backup_round8_before_round10';assert not backup.exists();backup.mkdir()
for task in ['pingpang','basketball']:shutil.copytree(root/task/'participant',backup/task/'participant')
for file in ['weights/clf.onnx','configs/sequence.json']:
 shutil.copy2(root/'r10_bb_scene_finetune'/file,root/'basketball/participant'/file)
changed=[]
for name,digest in incumbent['files'].items():
 if hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()!=digest:changed.append(name)
assert sorted(changed)==['participant/basketball/participant/configs/sequence.json','participant/basketball/participant/weights/clf.onnx']
(stage/'deployment_change_list.json').write_text(json.dumps({'changed_files':changed,'backup':str(backup)},indent=2))
print('BOUNDED_FINE_TUNING_DEPLOYED_TWO_CHANGED_FILES',flush=True)
PY
/opt/conda/envs/conda_env/bin/python3 /participant/basketball/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 /participant/basketball/scripts/check_env.py
DUAL_TASK=basketball DUAL_VARIANT=formal DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
cp /participant/dual_eval/latest_basketball_formal.txt /participant/small_changes_round10/r10_bb_formal_run.txt
DUAL_TASK=basketball DUAL_VARIANT=repeat DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
cp /participant/dual_eval/latest_basketball_repeat.txt /participant/small_changes_round10/r10_bb_repeat_run.txt
printf 'ROUND10_OFFICIAL_ENTRY_TWO_REPETITIONS_FINISHED\n'
