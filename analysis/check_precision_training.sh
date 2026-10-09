set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
import pathlib,json,importlib.metadata
root=pathlib.Path('/participant/codex_bb')
for name in ['train_reid_v1','train_player_v1']:
    p=root/name/'train.log'
    if p.exists():
        lines=p.read_text(errors='replace').splitlines();print('TRAINING_LOG',name,'\n'.join(lines[-5:]))
    for f in ['baseline.json','summary.json','old_detector/metrics.json','new_detector/metrics.json']:
        p=root/name/f
        if p.exists():print('METRIC',name,f,p.read_text()[:2200])
before=json.loads((root/'training_tools/base_versions.json').read_text())
after={n:importlib.metadata.version(n) for n in before}
assert before==after,'Base packages changed'
print('BASE_ENVIRONMENT_UNCHANGED',after)
print('TRAINING_PROCESSES')
for p in pathlib.Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        args=(p/'cmdline').read_bytes().split(b'\0')
        if args and b'python' in args[0] and any(x.endswith((b'train_reid_v1.py',b'train_player_v1.py',b'eval_player_detector.py')) for x in args):
            print(p.name,b' '.join(args[:4]).decode(errors='replace'))
    except OSError:pass
PY
