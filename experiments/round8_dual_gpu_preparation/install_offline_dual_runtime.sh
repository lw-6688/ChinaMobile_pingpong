set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
import os,signal
for path in Path('/proc').iterdir():
 if not path.name.isdigit():continue
 try:args=(path/'cmdline').read_bytes().split(b'\0')
 except OSError:continue
 if b'pip' in args and b'install' in args and b'onnx==1.16.2' in args and b'--no-deps' in args:
  print('STOP_OWN_SLOW_RUNTIME_DOWNLOAD',path.name,flush=True);os.kill(int(path.name),signal.SIGTERM)
PY
export PIP_NO_INDEX=1
export PIP_FIND_LINKS=/root/contest_staging/wheels
"$PY" -m pip install --no-deps onnx==1.16.2 onnxruntime-gpu==1.18.1 scipy==1.13.1 opencv-python-headless==4.10.0.84 av==17.1.0 protobuf==4.25.3 flatbuffers==24.3.25 coloredlogs==15.0.1 humanfriendly==10.0
if ! test -f /root/contest_staging/wheels/tensorrt_libs-8.6.1-py2.py3-none-manylinux_2_17_x86_64.whl; then
  printf 'BASE_RUNTIME_INSTALLED_WAITING_FOR_TENSORRT\n'
  exit 0
fi
export PIP_NO_DEPS=1
"$PY" -m pip install --no-deps tensorrt-libs==8.6.1 tensorrt-bindings==8.6.1
"$PY" -m pip install --no-deps --no-build-isolation tensorrt==8.6.1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cublas/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}
"$PY" - <<'PY'
import torch,numpy,tensorrt,onnxruntime,cv2,av,scipy
assert torch.__version__=='2.1.2+cu118' and numpy.__version__=='1.26.4'
assert tensorrt.__version__.startswith('8.6.') and onnxruntime.__version__=='1.18.1'
print('PINNED_RUNTIME_READY',torch.__version__,numpy.__version__,tensorrt.__version__,onnxruntime.__version__,flush=True)
for device in range(2):
 with torch.cuda.device(device):print('ACTUAL_GPU_READY',device,torch.arange(16.,device='cuda').square().sum().item(),flush=True)
PY
