python3 - <<'PY'
import pathlib,subprocess,os
p=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
print('CURRENT_GPU',p.returncode,p.stdout.strip(),p.stderr.strip())
for l in pathlib.Path('/proc/self/mountinfo').read_text().splitlines():
 if ' /sys/fs/cgroup/devices ' in l:print('DEVICE_CGROUP_MOUNT',l)
status=pathlib.Path('/proc/self/status').read_text()
eff=int(next(l.split()[1] for l in status.splitlines() if l.startswith('CapEff:')),16)
print('HAS_SYS_ADMIN_CAPABILITY',bool(eff&(1<<21)))
p=pathlib.Path('/sys/fs/cgroup/devices/devices.allow')
print('DEVICE_ALLOW_FILE',p.exists(),'os_access_write',os.access(p,os.W_OK))
print('DEVICE_RULES',pathlib.Path('/sys/fs/cgroup/devices/devices.list').read_text())
PY
