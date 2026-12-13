python3 - <<'PY'
import pathlib,os,stat,json
for p in pathlib.Path('/dev').glob('nvidia*'):
 s=p.stat()
 if not stat.S_ISCHR(s.st_mode):continue
 try:
  fd=os.open(str(p),os.O_RDONLY);os.close(fd);result='OPEN_OK'
 except OSError as e:result=f'OPEN_FAILED errno={e.errno} {e.strerror}'
 print('DEVICE_ACCESS',str(p),os.major(s.st_rdev),os.minor(s.st_rdev),result)
for name in ['/sys/fs/cgroup/devices/devices.list','/sys/fs/cgroup/cpu/cpu.cfs_quota_us','/sys/fs/cgroup/cpu/cpu.cfs_period_us','/sys/fs/cgroup/memory/memory.limit_in_bytes']:
 p=pathlib.Path(name)
 if p.exists():print('CGROUP',name,p.read_text().strip())
PY
