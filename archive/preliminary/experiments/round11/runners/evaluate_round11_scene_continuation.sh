set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import ast,hashlib,json,shutil
root=Path('/participant');stage=root/'small_changes_round11'
report=json.loads((stage/'training_report.json').read_text())
assert report['predeclared_milestones']==[20,40] and report['original_anchor_retained']
incumbent=root/'basketball/participant'
assert hashlib.sha256((incumbent/'weights/clf.onnx').read_bytes()).hexdigest()=='30adba4db0fa302925814f9e6f260cb0f0c7aeef0e98ca2ad27295a876390b90'
eligible=[]
for step,trial in report['candidates'].items():
    if not trial['eligible_for_full_evaluation']:
        print('SOURCE_REGRESSION_SKIP',step,flush=True);continue
    assert trial['max_cumulative_relative_tensor_drift']<=.005001
    name='r11_bb_scene_extra'+step;dst=root/name
    assert not dst.exists();shutil.copytree(incumbent,dst)
    source=stage/('scene_extra'+step)/'clf.onnx'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==trial['onnx_sha256']
    shutil.copy2(source,dst/'weights/clf.onnx')
    path=dst/'configs/sequence.json';options=json.loads(path.read_text());options['scene_threshold']=trial['source_validation']['threshold'];path.write_text(json.dumps(options,indent=2))
    eligible.append(name)
(stage/'eligible_candidates.json').write_text(json.dumps(eligible,indent=2))
(stage/'eligible_candidates.txt').write_text(''.join(name+'\n' for name in eligible))
print('ROUND11_ELIGIBLE_CANDIDATES',eligible,flush=True)
PY
while IFS= read -r CANDIDATE; do
    DUAL_TASK=basketball DUAL_VARIANT=candidate DUAL_SOLUTION="${CANDIDATE}.solution:Solution" bash /root/contest_staging/run_same_task_gpu_eval.sh < /dev/null
    cp /participant/dual_eval/latest_basketball_candidate.txt "/participant/small_changes_round11/${CANDIDATE}_run.txt"
done < /participant/small_changes_round11/eligible_candidates.txt
printf 'ROUND11_CONTINUATION_EVALUATION_COMPLETE\n'
