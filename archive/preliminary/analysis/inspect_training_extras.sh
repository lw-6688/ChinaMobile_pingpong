set -euo pipefail
python3 - <<'PY'
from pathlib import Path
root=Path('/participant/codex_bb/training_tools/vendor')
print('VENDOR_ENTRIES',[x.name for x in root.iterdir()])
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        args=(p/'cmdline').read_bytes().split(b'\0')
        if args and b'python' in args[0] and (b'pip' in args or any(x.endswith(b'train_reid_v1.py') for x in args)):
            print('BACKGROUND_PROCESS',p.name,b' '.join(args[:8]).decode(errors='replace'))
    except OSError:pass
for p in Path('/tmp').glob('pip-unpack-*/*polars*.whl'):
    print('POLARS_PARTIAL_DOWNLOAD',p.name,p.stat().st_size)
PY
