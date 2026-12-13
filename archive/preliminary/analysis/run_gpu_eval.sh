set -euo pipefail
WORK=/participant/codex_pp
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant:/participant/pingpang
"$PY" - <<'PY'
import torch,subprocess,os
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable: stop before inference and do not score previous outputs')
torch.zeros(1,device='cuda')
p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True)
if p.returncode:
    raise RuntimeError('GPU process query failed; do not start another test')
other=[line for line in p.stdout.splitlines() if line.strip() and line.split(',')[0].strip()!=str(os.getpid())]
if other:
    raise RuntimeError('GPU is already occupied: '+'; '.join(other))
print('CUDA_PREFLIGHT_OK',torch.cuda.get_device_name(0),flush=True)
PY
OUT=$(mktemp -d "$WORK/runs/velocity-XXXXXXXX")
echo "NEW_OUTPUT=$OUT"
if [ -d /participant/out_selftest/pingpang/trt_cache ]; then
  cp -a /participant/out_selftest/pingpang/trt_cache "$OUT/trt_cache"
fi
"$PY" /participant/pingpang/run.py \
  --input /participant/pingpang/public_data --output "$OUT" \
  --solution "${CODEX_SOLUTION:-codex_pp.solution:Solution}" --decoder "${CODEX_PP_DECODER:-cpu}"
"$PY" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);s=json.loads((root/'run_status.json').read_text())
assert s['status']=='ok',s['status']
assert len(s['videos'])==15 and all(v['status']=='ok' for v in s['videos'])
assert s['totals']['frames']==2109,s['totals']
assert s['validation']['n_errors']==0,s['validation']
assert (root/'predictions.jsonl').exists()
print('ALL_15_VIDEOS_AND_SCHEMA_OK',flush=True)
print('PERFORMANCE',json.dumps(s['performance']),flush=True)
PY
"$PY" /participant/tools/pp_eval.py \
  --pred "$OUT/predictions.jsonl" \
  --manifest /participant/pingpang/public_data/manifest.json \
  --gt /participant/pingpang/public_data/gt_public.jsonl --json > "$OUT/score.json"
"$PY" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);s=json.loads((r/'score.json').read_text());run=json.loads((r/'run_status.json').read_text())
exact=sum(25*2*s['per_angle'][a]['tp']/max(2*s['per_angle'][a]['tp']+s['per_angle'][a]['fp']+s['per_angle'][a]['fn'],1) for a in ['0','45','90'])
s['effect_score_75_exact']=exact
(r/'score.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
print('VERIFIED_RESULT',json.dumps({'output_dir':str(r),'effect_score_75':exact,'per_angle':s['per_angle'],'overall':s['overall'],'performance':run['performance']},ensure_ascii=False),flush=True)
Path('/participant/codex_pp/latest_verified_run.txt').write_text(str(r)+'\n')
PY
