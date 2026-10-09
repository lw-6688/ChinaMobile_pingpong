python3 - <<'PY'
import subprocess,pathlib,json,datetime
print('REMOTE_UTC',datetime.datetime.now(datetime.timezone.utc).isoformat())
for argv in [
 ['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],
 ['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader']
]:
 p=subprocess.run(argv,capture_output=True,text=True,timeout=10)
 print('GPU_QUERY',p.returncode,p.stdout.strip(),p.stderr.strip())
r=pathlib.Path('/participant/tools/bb/out/round2_v2')
p=subprocess.run(['ps','-eo','pid,etimes,pcpu,stat,args'],capture_output=True,text=True,timeout=10)
for line in p.stdout.splitlines():
 if 'basketball/run.py' in line and 'PYREMOTE' not in line and not line.lstrip().startswith(str(__import__('os').getpid())+' '):
  print('EVAL_PROCESS',line[:300])
for f in (r/'trt_cache').rglob('*.engine'):
 print('BASKETBALL_ENGINE',str(f),f.stat().st_size)
for name in ['run.log','run_status.json','score.json']:
 f=r/name
 if f.exists():
  print('FILE',name)
  if name=='run.log':print(f.read_text(errors='replace')[-1200:])
  else:
   d=json.loads(f.read_text())
   print({k:d.get(k) for k in ['status','finished_at','performance','effect_score_75','idf1','mota']})
PY
