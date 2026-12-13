python3 - <<'PY'
import pathlib,os,json
print('GPU_DEVICE_NODES',[str(p) for p in pathlib.Path('/dev').glob('nvidia*')])
print('VISIBLE_DEVICES',{k:os.environ.get(k) for k in ['NVIDIA_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','NVIDIA_DRIVER_CAPABILITIES']})
print('UID',os.getuid())
p=pathlib.Path('/proc/driver/nvidia/gpus')
if p.exists():
 for info in p.glob('*/information'):
  print('DRIVER_REGISTERED_GPU',str(info),info.read_text())
for name in ['/proc/self/cgroup','/proc/self/mountinfo']:
 p=pathlib.Path(name)
 lines=p.read_text().splitlines()
 print(name,'\n'.join(l for l in lines if 'cgroup' in l or name.endswith('cgroup'))[:1800])
PY
