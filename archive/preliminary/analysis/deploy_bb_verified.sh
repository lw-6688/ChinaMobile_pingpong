set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export PYTHONPATH=/participant:/participant/basketball
"$PY" - <<'PY'
import json,pathlib,hashlib,shutil,os,datetime
root=pathlib.Path('/participant/codex_bb');active=pathlib.Path('/participant/basketball/participant')
gpu=pathlib.Path((root/'latest_gate_buffered_gpu.txt').read_text().strip())
cpu=pathlib.Path((root/'latest_gate_buffered_cpu.txt').read_text().strip())
fast=pathlib.Path((root/'latest_gate_fast_cpu.txt').read_text().strip())
for run in [gpu,cpu]:
    s=json.loads((run/'run_status.json').read_text());scores=json.loads((run/'verified_scores.json').read_text())
    assert s['status']=='ok' and len(s['videos'])==2 and all(v['status']=='ok' for v in s['videos'])
    assert s['totals']['frames']==1500 and s['validation']['n_errors']==0
    assert s['performance']['infer_fps']>50
    assert scores['default']['effect_score_75']>=34.4 and scores['strict']['effect_score_75']>=26.49
assert (cpu/'predictions.jsonl').read_bytes()==(fast/'predictions.jsonl').read_bytes()
backup=root/'backup/opencode_v2_20261009'
for name in ['solution.py','tracker.py','player_detector.py','weights/player.onnx']:
    assert (active/name).read_bytes()==(backup/name).read_bytes(),'Concurrent code change: '+name
for proc in pathlib.Path('/proc').iterdir():
    if proc.name.isdigit() and int(proc.name)!=os.getpid():
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        running=bool(args and pathlib.Path(args[0].decode(errors='replace')).name.startswith('python') and b'/participant/basketball/run.py' in args[1:])
        assert not running,'Basketball inference is still running'
source=root/'gate_buffered'
files=['runtime.py','tracker.py','weights/clf.onnx','solution.py']
for name in files:
    tmp=active/(name+'.codex-deploy');shutil.copy2(source/name,tmp);os.replace(tmp,active/name)
record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'files':{n:hashlib.sha256((active/n).read_bytes()).hexdigest() for n in files},
        'cpu_run':str(cpu),'gpu_run':str(gpu),'rollback':str(backup)}
(root/'deployment.json').write_text(json.dumps(record,indent=2))
from participant.solution import Solution,CLF_PATH
assert pathlib.Path(CLF_PATH)==active/'weights/clf.onnx' and pathlib.Path(CLF_PATH).exists()
print('ACTIVE_BASKETBALL_DEPLOYED_WITH_SELF_CONTAINED_CLASSIFIER',record)
PY
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
CODEX_BB_VARIANT=active CODEX_BB_DECODER=gpu bash /participant/codex_bb/run_bb_eval.sh
