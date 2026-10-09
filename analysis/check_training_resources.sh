set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
"$PY" - <<'PY'
from pathlib import Path
import json,os,shutil,importlib.util,subprocess
for root in ['/root','/participant','/tmp','/mnt','/data','/opt/conda/envs']:
    p=Path(root)
    if p.exists():print('ROOT_ENTRIES',root,[x.name for x in p.iterdir()][:35])
for root in ['/root/bb_train_data','/root/pp_train_data','/participant/bb_train_data','/participant/pp_train_data']:
    p=Path(root)
    if p.exists():print('TRAINING_DATA',root,[x.name for x in p.iterdir()][:12])
print('DISK',shutil.disk_usage('/participant')._asdict())
import onnx
p=Path('/participant/basketball/participant/weights/player.onnx')
m=onnx.load(str(p),load_external_data=False)
print('OLD_DETECTOR',{'bytes':p.stat().st_size,'producer':m.producer_name,'metadata':{x.key:x.value[:200] for x in m.metadata_props},'inputs':[(x.name,[d.dim_value for d in x.type.tensor_type.shape.dim]) for x in m.graph.input]})
print('GPU',subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip())
print('PACKAGE_PATHS',{n:importlib.util.find_spec(n).origin if importlib.util.find_spec(n) else None for n in ['torch','torchvision','ultralytics','onnxruntime']})
PY
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
