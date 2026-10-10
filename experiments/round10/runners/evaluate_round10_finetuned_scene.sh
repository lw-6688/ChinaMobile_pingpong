set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,shutil
root=Path('/participant');report=json.loads((root/'small_changes_round10/scene_finetune/training_report.json').read_text())
assert report['eligible_for_full_evaluation'] and report['max_relative_tensor_drift']<=.005001
dst=root/'r10_bb_scene_finetune';assert not dst.exists();shutil.copytree(root/'basketball/participant',dst)
shutil.copy2(root/'small_changes_round10/scene_finetune/clf.onnx',dst/'weights/clf.onnx')
p=dst/'configs/sequence.json';opts=json.loads(p.read_text());opts['scene_threshold']=report['source_validation']['threshold'];p.write_text(json.dumps(opts,indent=2))
print('BOUNDED_FINE_TUNED_SCENE_CANDIDATE_READY',flush=True)
PY
DUAL_TASK=basketball DUAL_VARIANT=candidate DUAL_SOLUTION=r10_bb_scene_finetune.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
cp /participant/dual_eval/latest_basketball_candidate.txt /participant/small_changes_round10/r10_bb_scene_finetune_run.txt
printf 'ROUND10_BOUNDED_FINE_TUNING_FULL_EVALUATION_FINISHED\n'
