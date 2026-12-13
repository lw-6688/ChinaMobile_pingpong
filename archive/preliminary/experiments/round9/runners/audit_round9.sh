set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 /participant/pingpang/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 /participant/basketball/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,hashlib,torch
root=Path('/participant')
report=json.loads((root/'dual_eval/release/verified_round8.json').read_text())
for name,expected in report['files'].items():
 assert name.startswith('participant/')
 assert hashlib.sha256((root/name.removeprefix('participant/')).read_bytes()).hexdigest()==expected,name
assert torch.cuda.device_count()==2
gpu=[]
for i in range(2):
 with torch.cuda.device(i):
  value=torch.arange(16,device=f'cuda:{i}').square().sum().item();assert value==1240;gpu.append(value)
result={'round8_incumbent_all_inference_files_unchanged':True,'inference_file_count':len(report['files']),'two_gpu_compute_results':gpu,'current_incumbent':'round8','new_candidates_deployed':False}
(root/'precision_tradeoff_round9/incumbent_audit.json').write_text(json.dumps(result,indent=2))
print('ROUND9_INCUMBENT_AND_GPU_VERIFIED',json.dumps(result),flush=True)
PY
