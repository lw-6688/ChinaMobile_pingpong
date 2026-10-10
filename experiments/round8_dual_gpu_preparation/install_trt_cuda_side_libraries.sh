set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import urllib.request,time,hashlib,zipfile,json,subprocess,sys
for package,version in [('nvidia-cublas-cu12','12.1.3.1'),('nvidia-cuda-runtime-cu12','12.1.105')]:
 with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/{version}/json',timeout=20) as r:metadata=json.load(r)
 item=next(i for i in metadata['urls'] if i['filename'].endswith('manylinux1_x86_64.whl'))
 size=item['size'];url=item['url'];dest=Path('/root/contest_staging/wheels')/item['filename'];temp=dest.with_suffix('.partial')
 with temp.open('wb') as f:f.truncate(size)
 chunk=2*1024*1024;started=time.monotonic()
 def part(start):
  end=min(start+chunk,size)-1
  for attempt in range(4):
   try:
    request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(request,timeout=45) as response:
     data=response.read();assert len(data)==end-start+1
    with temp.open('r+b') as f:f.seek(start);f.write(data)
    return len(data)
   except Exception:
    if attempt==3:raise
    time.sleep(attempt+1)
 with ThreadPoolExecutor(max_workers=32) as pool:
  done=0;last=started
  for future in as_completed([pool.submit(part,s) for s in range(0,size,chunk)]):
   done+=future.result()
   if time.monotonic()-last>20:print('CUDA_SIDE_LIBRARY_DOWNLOAD',package,round(done/size*100,1),flush=True);last=time.monotonic()
 assert hashlib.sha256(temp.read_bytes()).hexdigest()==item['digests']['sha256']
 with zipfile.ZipFile(temp) as z:assert z.testzip() is None
 temp.replace(dest)
 subprocess.run([sys.executable,'-m','pip','install','--no-deps',str(dest)],check=True)
 print('CUDA_SIDE_LIBRARY_INSTALLED',package,version,round(time.monotonic()-started,1),flush=True)
PY
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cublas/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
import torch,numpy,tensorrt,onnxruntime
assert torch.__version__=='2.1.2+cu118' and numpy.__version__=='1.26.4' and tensorrt.__version__=='8.6.1' and onnxruntime.__version__=='1.18.1'
print('PINNED_RUNTIME_READY',torch.__version__,tensorrt.__version__,onnxruntime.__version__,flush=True)
for i in range(2):print('GPU_REAL_COMPUTE',i,torch.arange(16,device=f'cuda:{i}').square().sum().item(),flush=True)
PY
