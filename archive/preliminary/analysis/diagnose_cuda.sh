set -uo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
"$PY" - <<'PY'
import pathlib,subprocess,os,ctypes,json
for argv in [
 ['nvidia-smi','--query-gpu=uuid,pstate,temperature.gpu,power.draw,clocks.current.graphics,clocks.current.memory','--format=csv,noheader'],
 ['ls','-l','/dev/nvidia0','/dev/nvidiactl','/dev/nvidia-uvm'],
 ['ldconfig','-p']]:
 p=subprocess.run(argv,capture_output=True,text=True,timeout=10)
 output=p.stdout if argv[0]!='ldconfig' else '\n'.join(l for l in p.stdout.splitlines() if 'libcuda.so' in l or 'libnvidia-ml.so' in l)
 print('DIAG',argv,p.returncode,output.strip(),p.stderr.strip())
print('LD_LIBRARY_PATH',os.environ.get('LD_LIBRARY_PATH'))
lib=ctypes.CDLL('libcuda.so.1');r=lib.cuInit(0)
err=ctypes.c_char_p();lib.cuGetErrorName(r,ctypes.byref(err))
print('DRIVER_CU_INIT',r,err.value)
p=pathlib.Path('/proc/driver/nvidia/version');print('DRIVER_VERSION',p.read_text() if p.exists() else 'missing')
PY
