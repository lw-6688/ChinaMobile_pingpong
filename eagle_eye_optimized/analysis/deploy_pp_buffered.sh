set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export PYTHONPATH=/participant:/participant/pingpang
"$PY" - <<'PY'
import pathlib,json,hashlib,shutil,os,datetime
root=pathlib.Path('/participant/codex_pp');active=pathlib.Path('/participant/pingpang/participant')
run=pathlib.Path((root/'latest_verified_run.txt').read_text().strip())
s=json.loads((run/'run_status.json').read_text());score=json.loads((run/'score.json').read_text())
assert s['status']=='ok' and len(s['videos'])==15 and all(v['status']=='ok' for v in s['videos'])
assert s['totals']['frames']==2109 and s['validation']['n_errors']==0
assert s['performance']['infer_fps']>50 and s['solution_info']['runtime']=='persistent_buffers'
assert score['effect_score_75_exact']>=58.25
for name in ['solution.py','landing_events.py','ball_detector.py','weights/ball.onnx']:
    assert (active/name).read_bytes()==(root/name).read_bytes(),'Concurrent code change: '+name
for proc in pathlib.Path('/proc').iterdir():
    if proc.name.isdigit() and int(proc.name)!=os.getpid():
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        running=bool(args and pathlib.Path(args[0].decode(errors='replace')).name.startswith('python') and b'/participant/pingpang/run.py' in args[1:])
        assert not running,'Pingpong inference is still running'
backup=root/'backup/velocity_58_25_unbuffered'
assert not backup.exists(),'Buffered deployment already attempted; inspect state first'
shutil.copytree(active,backup,ignore=shutil.ignore_patterns('__pycache__'))
source=pathlib.Path('/participant/codex_pp_buffered')
files=['runtime.py','ball_detector.py','solution.py']
for name in files:
    tmp=active/(name+'.codex-deploy');shutil.copy2(source/name,tmp);os.replace(tmp,active/name)
record={'deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'files':{n:hashlib.sha256((active/n).read_bytes()).hexdigest() for n in files},
        'candidate_run':str(run),'rollback':str(backup)}
(root/'deployment_buffered.json').write_text(json.dumps(record,indent=2))
from participant.solution import Solution
print('ACTIVE_PINGPONG_BUFFERED_DEPLOYED',record)
PY
"$PY" /participant/pingpang/integrity.py --verify
CODEX_SOLUTION=participant.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
