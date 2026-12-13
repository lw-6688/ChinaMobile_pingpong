set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,hashlib,shutil
root=Path('/participant');stage=root/'small_changes_round11'
incumbent=json.loads((root/'small_changes_round10/release/verified_round10.json').read_text())
for name,digest in incumbent['files'].items():
    assert hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()==digest,name
training=json.loads((stage/'training_report.json').read_text())
candidates=[]
for step in [20,40]:
    name='r11_bb_scene_extra'+str(step);pointer=stage/(name+'_run.txt')
    trial=training['candidates'][str(step)]
    if not trial['eligible_for_full_evaluation']:continue
    assert pointer.exists(),name
    run=Path(pointer.read_text().strip());score=json.loads((run/'verified_scores.json').read_text());status=json.loads((run/'run_status.json').read_text())
    assert status['status']=='ok' and status['validation']['n_errors']==0 and status['totals']['frames']==1500 and status['totals']['cpu_fallback']==0
    assert trial['max_cumulative_relative_tensor_drift']<=.005001
    assert hashlib.sha256((root/name/'weights/clf.onnx').read_bytes()).hexdigest()==trial['onnx_sha256']
    candidates.append((score['estimated_total_100'],-step,name,score,trial))
assert candidates
best=max(candidates,key=lambda row:row[:2]);total,_,name,score,trial=best
assert total>incumbent['results']['basketball']['estimated_total_100'], 'No improvement; keep incumbent.'
backup=stage/'backup_round10_before_round11';assert not backup.exists();backup.mkdir()
for task in ['pingpang','basketball']:shutil.copytree(root/task/'participant',backup/task/'participant')
for relative in ['weights/clf.onnx','configs/sequence.json']:
    shutil.copy2(root/name/relative,root/'basketball/participant'/relative)
changed=[name for name,digest in incumbent['files'].items() if hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()!=digest]
assert sorted(changed)==['participant/basketball/participant/configs/sequence.json','participant/basketball/participant/weights/clf.onnx']
(stage/'adopted_candidate.json').write_text(json.dumps({'name':name,'score':score,'training':trial,'backup':str(backup),'changed_files':changed},indent=2))
print('ROUND11_IMPROVEMENT_DEPLOYED',name,total,flush=True)
PY
/opt/conda/envs/conda_env/bin/python3 /participant/basketball/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 /participant/basketball/scripts/check_env.py
DUAL_TASK=basketball DUAL_VARIANT=formal DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh < /dev/null
cp /participant/dual_eval/latest_basketball_formal.txt /participant/small_changes_round11/r11_bb_formal_run.txt
DUAL_TASK=basketball DUAL_VARIANT=repeat DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh < /dev/null
cp /participant/dual_eval/latest_basketball_repeat.txt /participant/small_changes_round11/r11_bb_repeat_run.txt
printf 'ROUND11_OFFICIAL_ENTRY_TWO_REPETITIONS_COMPLETE\n'
