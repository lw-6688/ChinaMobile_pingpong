python3 - <<'PY'
import pathlib, subprocess, datetime
print('REMOTE_UTC', datetime.datetime.now(datetime.timezone.utc).isoformat())
p = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
print('GPU', p.returncode, p.stdout.strip(), p.stderr.strip())
p = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
print('GPU_PROCESSES', p.stdout.strip(), p.stderr.strip())
for proc in pathlib.Path('/proc').iterdir():
    if not proc.name.isdigit():
        continue
    try:
        args = [x.decode(errors='replace') for x in (proc/'cmdline').read_bytes().split(bytes([0])) if x]
        if args and pathlib.Path(args[0]).name.startswith('python') and any('run.py' in x or 'train_' in x or 'pp_train.py' in x for x in args[1:]):
            print('WORK_PROCESS', proc.name, args)
    except OSError:
        pass
for f in ['/participant/out_selftest/basketball/run.log','/participant/out_selftest/basketball/run_status.json']:
    path=pathlib.Path(f)
    if path.exists():
        print('FILE',f,'MTIME',path.stat().st_mtime)
        print(path.read_text(errors='replace')[-1500:])
PY
