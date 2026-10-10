set -euo pipefail
export PYTHONUTF8=1
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cublas/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}
export PATH=/opt/conda/envs/conda_env/bin:$PATH
PY=/opt/conda/envs/conda_env/bin/python3
TASK=${DUAL_TASK:?Specify DUAL_TASK}
VARIANT=${DUAL_VARIANT:?Specify DUAL_VARIANT}
SOLUTION=${DUAL_SOLUTION:?Specify DUAL_SOLUTION}
ENTRY=$SOLUTION
if test "$VARIANT" != baseline; then
  export DUAL_TARGET=$SOLUTION
  ENTRY=dual_telemetry:Solution
fi
case "$TASK" in basketball|pingpang) ;; *) exit 2 ;; esac
case "$VARIANT" in baseline|candidate|formal|repeat) ;; *) exit 2 ;; esac
export PYTHONPATH=/participant:/participant/$TASK
mkdir -p /participant/dual_eval/runs
OUT=$(mktemp -d /participant/dual_eval/runs/${TASK}-${VARIANT}-XXXXXXXX)
if test -f /participant/dual_eval/latest_${TASK}_baseline.txt; then
  PREVIOUS=$(cat /participant/dual_eval/latest_${TASK}_baseline.txt)
  cp -a "$PREVIOUS/trt_cache" "$OUT/trt_cache"
fi
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1 > "$OUT/gpu_usage.csv" &
MONITOR=$!
trap 'kill "$MONITOR" 2>/dev/null || true' EXIT
"$PY" /participant/$TASK/run.py --input /participant/$TASK/public_data --output "$OUT" --solution "$ENTRY" --decoder gpu
kill "$MONITOR" 2>/dev/null || true
trap - EXIT
"$PY" - "$TASK" "$VARIANT" "$OUT" "$SOLUTION" <<'PY'
from pathlib import Path
import json,sys,subprocess,hashlib,csv
task,variant,output,solution=sys.argv[1:];run=Path(output)
status=json.loads((run/'run_status.json').read_text(encoding='utf-8'))
assert status['status']=='ok' and status['validation']['n_errors']==0
assert len(status['videos'])==(15 if task=='pingpang' else 2) and all(v['status']=='ok' for v in status['videos'])
assert status['totals']['frames']==(2109 if task=='pingpang' else 1500)
assert status['solution_info']['backend'].startswith('tensorrt_')
assert status['totals'].get('cpu_fallback',0)==0,'Require actual GPU decoder'
root=Path('/participant')/task/'public_data'
args=[sys.executable,'/participant/tools/'+('pp_eval.py' if task=='pingpang' else 'bb_eval.py'),'--pred',str(run/'predictions.jsonl'),'--manifest',str(root/'manifest.json'),'--gt',str(root/'gt_public.jsonl'),'--json']
if task=='basketball':args+=['--fp-strict']
score=json.loads(subprocess.check_output(args,text=True,encoding='utf-8'))
fps=status['performance']['infer_fps'];speed=min(25,1+24*(max(fps,1)-1)/49)
samples=list(csv.DictReader((run/'gpu_usage.csv').open(encoding='utf-8')))
memory={};active={}
for row in samples:
 row={k.strip():v.strip() for k,v in row.items()};index=int(row['index'])
 mem=float(row['memory.used [MiB]'].split()[0]);util=float(row['utilization.gpu [%]'].split()[0])
 memory[index]=max(memory.get(index,0),mem);active[index]=active.get(index,0)+int(util>0)
assert all(v<24576 for v in memory.values())
result={'task':task,'variant':variant,'solution':solution,'output_dir':output,'performance':status['performance'],'precision_score_75':score['effect_score_75'],
 'speed_score_25':speed,'estimated_total_100':score['effect_score_75']+speed,'score':score,
 'predictions_sha256':hashlib.sha256((run/'predictions.jsonl').read_bytes()).hexdigest(),'gpu_peak_memory_mib':memory,'gpu_active_samples':active}
(run/'verified_scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
Path('/participant/dual_eval/latest_'+task+'_'+variant+'.txt').write_text(output+'\n',encoding='utf-8')
summary={k:v for k,v in result.items() if k!='score'}
print('SAME_TASK_FULL_GPU_EVALUATION',json.dumps(summary,ensure_ascii=False),flush=True)
PY
