set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant:/participant/basketball
PY=/opt/conda/envs/conda_env/bin/python3
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
OUT=$(mktemp -d /participant/codex_bb/runs/round5-XXXXXXXX)
cp -a /participant/codex_bb/train_player_v1/new_detector/trt_cache "$OUT/trt_cache"
"$PY" /participant/basketball/run.py --input /participant/basketball/public_data --output "$OUT" --solution "${ROUND2_SOLUTION:-round5_bb_capture.solution:Solution}" --decoder gpu
"$PY" - "$OUT" "${ROUND2_POINTER:-latest_round5_capture.txt}" <<'PY'
from pathlib import Path
import json,sys
sys.path.insert(0,'/participant/tools');import bb_eval as b
p=Path(sys.argv[1]);s=json.loads((p/'run_status.json').read_text(encoding='utf-8'))
assert s['status']=='ok' and s['validation']['n_errors']==0 and len(s['videos'])==2 and all(v['frames']==750 and v['status']=='ok' for v in s['videos'])
assert s['solution_info']['backend']=='tensorrt_cached' and s['totals']['frames']==1500
inp=Path('/participant/basketball/public_data');pred=b.load_jsonl(p/'predictions.jsonl');gt=b.load_jsonl(inp/'gt_public.jsonl');manifest=b.load_manifest(inp/'manifest.json')
fps=s['performance']['infer_fps'];speed=min(25,1+24*(max(fps,1)-1)/49)
result={'output_dir':str(p),'performance':s['performance'],'speed_score_25':speed,'default':b.eval_dataset(pred,gt,manifest,False),'strict':b.eval_dataset(pred,gt,manifest,True)}
for k in ['default','strict']:result[k]['estimated_total_100']=result[k]['effect_score_75']+speed
(p/'verified_scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
assert sys.argv[2] in ['latest_round5_half2.txt','latest_round5_half1.txt','latest_round5_halfflip.txt','latest_round5_formal.txt','latest_round5_repeat.txt','latest_round5_gate99.txt','latest_round5_gate98.txt']
(Path('/participant/codex_bb')/sys.argv[2]).write_text(str(p)+'\n',encoding='utf-8')
print('ROUND5_MEASURED_FULL_RESULT',json.dumps(result,ensure_ascii=False),flush=True)
PY
