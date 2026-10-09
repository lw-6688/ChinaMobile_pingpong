set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
import json,hashlib,os,shutil
from pathlib import Path
work=Path('/participant/codex_pp')
active=Path('/participant/pingpang/participant')
baseline=work/'backup/reference_45_80'
run=Path((work/'latest_verified_run.txt').read_text().strip())
if work/'runs' not in run.parents:
    raise RuntimeError('Verified run is outside the expected work directory')
status=json.loads((run/'run_status.json').read_text())
score=json.loads((run/'score.json').read_text())
if status['status']!='ok' or status['totals']['ok']!=15 or status['validation']['n_errors']:
    raise RuntimeError('Full inference or output validation did not pass')
if score['effect_score_75']<=45.802 or status['performance']['infer_fps']<50:
    raise RuntimeError('Candidate has not passed the accuracy and speed gates')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for name in ['solution.py','ball_detector.py','weights/ball.onnx']:
    if sha(active/name)!=sha(baseline/name):
        raise RuntimeError('Active pingpang package changed after backup: '+name)
if sha(active/'weights/ball.onnx')!=sha(work/'weights/ball.onnx'):
    raise RuntimeError('The active detector model differs from the tested model')
if sha(active/'ball_detector.py')!=sha(work/'ball_detector.py'):
    raise RuntimeError('The active decoder differs from the tested decoder')
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:args=(proc/'cmdline').read_bytes().split(bytes([0]))
    except OSError:continue
    if any(arg.decode(errors='replace').endswith('/pingpang/run.py') for arg in args):
        raise RuntimeError('Pingpang inference is running; do not replace its code')
# Only the two participant-code files change; official framework is untouched.
for name in ['landing_events.py','solution.py']:
    temp=active/(name+'.codex-install')
    shutil.copy2(work/name,temp)
    os.replace(temp,active/name)
result={'deployed_files':['landing_events.py','solution.py'],
        'verified_run':str(run),'effect_score_75':score.get('effect_score_75_exact',score['effect_score_75']),
        'infer_fps':status['performance']['infer_fps'],'rollback_solution':str(baseline/'solution.py')}
(work/'deployment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('DEPLOYED_VERIFIED_PINGPANG',json.dumps(result,ensure_ascii=False),flush=True)
PY
PYTHONPATH=/participant/pingpang "$PY" - <<'PY'
from participant.solution import Solution
from participant.landing_events import detect_events
assert detect_events([(i,i*20.,y,.99) for i,y in enumerate([0.,30.,60.,66.,72.,90.])])[0][0]==2
print('ACTIVE_PACKAGE_IMPORT_OK')
PY
