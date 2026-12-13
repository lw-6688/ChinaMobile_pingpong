python3 - <<'PY'
import pathlib,json,datetime
root=pathlib.Path('/participant/tools/bb/out')
files=sorted(root.rglob('run_status.json'),key=lambda p:p.stat().st_mtime,reverse=True) if root.exists() else []
for p in files[:4]:
 d=json.loads(p.read_text()); print('BB_RUN',str(p.parent),{k:d.get(k) for k in ['status','finished_at','performance']})
for name in ['solution.py','tracker.py']:
 p=pathlib.Path('/participant/basketball/participant')/name
 print('BB_CODE',name,'mtime',datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat())
 for l in p.read_text().splitlines():
  if 'CLF_STRIDE' in l or 'providers=' in l: print(l.strip())
for p in sorted(root.rglob('*score*.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:4]:
 print('BB_SCORE',str(p),p.read_text()[:3500])
PY
