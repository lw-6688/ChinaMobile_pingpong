set -euo pipefail
python3 - <<'PY'
from pathlib import Path
import subprocess,time
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        args=(p/'cmdline').read_bytes().split(b'\0')
        if args and b'python' in args[0] and any(x.endswith((b'train_player_v1.py',b'eval_player_detector.py')) for x in args):
            print('PROCESS',p.name,b' '.join(args[:5]).decode(),(p/'status').read_text()[:700])
    except OSError:pass
for root in ['/participant/tools/bb/out/round3_stride5/trt_cache','/participant/codex_bb/train_player_v1/old_detector/trt_cache']:
    p=Path(root)
    if p.exists():print('TRT_CACHE',root,[(x.name,x.stat().st_size) for x in p.iterdir()])
print('CORE_TRT_CACHE_CODE','\n'.join(Path('/participant/basketball/core/trt.py').read_text().splitlines()[-120:]))
p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
print('GPU_STATE',p.returncode,p.stdout,p.stderr)
PY
