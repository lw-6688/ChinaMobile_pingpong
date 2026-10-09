set -euo pipefail
python3 - <<'PY'
import pathlib,os,stat,re,subprocess,json,datetime
scope=next(l.split(':',2)[2] for l in pathlib.Path('/proc/self/cgroup').read_text().splitlines() if l.split(':',2)[1]=='devices')
mount=next(l.split() for l in pathlib.Path('/proc/self/mountinfo').read_text().splitlines() if l.split()[4]=='/sys/fs/cgroup/devices')
assert mount[3]==scope and scope!='/' and 'cri-containerd-' in scope,'Device controller is not scoped to this container'
assert set(mount[5].split(','))=={'ro','nosuid','nodev','noexec','relatime'},'Unexpected mount flags; stop before changes'
info=list(pathlib.Path('/proc/driver/nvidia/gpus').glob('*/information'))
assert len(info)==1,'Ambiguous assigned GPU; do not grant additional devices'
text=info[0].read_text();minor=int(re.search(r'Device Minor:\s*(\d+)',text)[1])
uuid=re.search(r'GPU UUID:\s*(\S+)',text)[1]
paths=[pathlib.Path('/dev/nvidia'+str(minor)),pathlib.Path('/dev/nvidiactl'),pathlib.Path('/dev/nvidia-uvm'),pathlib.Path('/dev/nvidia-uvm-tools')]
rules=[]
for p in paths:
    s=p.stat();assert stat.S_ISCHR(s.st_mode)
    rules.append(f'c {os.major(s.st_rdev)}:{os.minor(s.st_rdev)} rw')
assert os.major(paths[0].stat().st_rdev)==195 and os.minor(paths[0].stat().st_rdev)==minor
cg=pathlib.Path('/sys/fs/cgroup/devices');before=(cg/'devices.list').read_text()
assert 'c 195:' not in before,'GPU permissions are already present; this recovery does not apply'
print('ASSIGNED_GPU_RECOVERY_SCOPE',uuid,paths[0],rules,flush=True)
rw=subprocess.run(['mount','-o','remount,bind,rw,nosuid,nodev,noexec,relatime',str(cg)],capture_output=True,text=True,timeout=10)
if rw.returncode:raise RuntimeError('Scoped remount denied: '+rw.stderr.strip())
added=[];success=False
try:
    for rule in rules:
        with (cg/'devices.allow').open('w') as f:f.write(rule+'\n')
        added.append(rule)
    for p in paths:
        fd=os.open(str(p),os.O_RDONLY);os.close(fd)
    check=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
    assert check.returncode==0,check.stderr+check.stdout
    visible=check.stdout.strip().splitlines();assert len(visible)==1 and uuid in visible[0],'Unexpected GPU allocation after repair'
    print('NVML_RECOVERED',check.stdout.strip(),flush=True)
    success=True
finally:
    if not success:
        for rule in reversed(added):
            with (cg/'devices.deny').open('w') as f:f.write(rule+'\n')
    ro=subprocess.run(['mount','-o','remount,bind,ro,nosuid,nodev,noexec,relatime',str(cg)],capture_output=True,text=True,timeout=10)
    assert ro.returncode==0,'Could not restore read-only mount: '+ro.stderr
if success:
    record={'restored_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_uuid':uuid,'rules':rules,
            'scope':'only this existing container and its assigned GPU','mount_readonly_restored':True}
    pathlib.Path('/participant/codex_bb/artifacts/gpu_recovery.json').write_text(json.dumps(record,indent=2))
    print('ONLY_ASSIGNED_GPU_RULES_RESTORED; CGROUP_MOUNT_READONLY_AGAIN',flush=True)
PY
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available()
x=torch.arange(16,device='cuda',dtype=torch.float32)
assert float((x*x).sum().item())==1240
torch.cuda.synchronize()
print('CUDA_ALLOCATION_AND_COMPUTE_RECOVERY_VERIFIED',torch.cuda.get_device_name(0))
PY
