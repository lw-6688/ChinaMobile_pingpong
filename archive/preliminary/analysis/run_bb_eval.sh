set -euo pipefail
WORK=/participant/codex_bb
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/participant:/participant/basketball
VARIANT=${CODEX_BB_VARIANT:-reference}
DECODER=${CODEX_BB_DECODER:-cpu}
case "$VARIANT" in reference|kalman|opencode_v2|gate_fast|gate_buffered|gate_scene_v3|reid_v1|reid_v2|reid_v3|camera_v1|player_v1|player_v2|player_scene_v1|player_scene_v2|player_reid_v1|player_reid_v2|player_reid_v3|player_reid_v4|active) ;; *) exit 2 ;; esac
"$PY" - <<'PY'
import torch,subprocess,os
assert torch.cuda.is_available(),'CUDA unavailable; no test started'
torch.zeros(1,device='cuda')
p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True)
assert p.returncode==0,p.stderr
other=[x for x in p.stdout.splitlines() if x.strip() and x.split(',')[0].strip()!=str(os.getpid())]
assert not other,'GPU occupied: '+str(other)
print('CUDA_PREFLIGHT_OK',flush=True)
PY
OUT=$(mktemp -d "$WORK/runs/$VARIANT-$DECODER-XXXXXXXX")
echo "NEW_OUTPUT=$OUT"
cp -a "${CODEX_BB_CACHE:-/participant/tools/bb/out/round3_stride5/trt_cache}" "$OUT/trt_cache"
SOLUTION="codex_bb.$VARIANT.solution:Solution"
if [ "$VARIANT" = active ]; then SOLUTION=participant.solution:Solution; fi
"$PY" /participant/basketball/run.py --input /participant/basketball/public_data --output "$OUT" --solution "$SOLUTION" --decoder "$DECODER"
"$PY" - "$OUT" "$VARIANT" "$DECODER" <<'PY'
import json,sys,pathlib
root=pathlib.Path(sys.argv[1]);s=json.loads((root/'run_status.json').read_text())
assert s['status']=='ok'
assert len(s['videos'])==2 and all(v['status']=='ok' and v['frames']==750 for v in s['videos'])
assert s['totals']['frames']==1500 and s['validation']['n_errors']==0
assert s['totals'].get('cpu_fallback',0)==0
assert s['solution_info']['backend']=='tensorrt_cached',s['solution_info']
sys.path.insert(0,'/participant/tools');import bb_eval as b
inp=pathlib.Path('/participant/basketball/public_data');vids=b.load_manifest(inp/'manifest.json')
gt=b.load_jsonl(inp/'gt_public.jsonl');pred=b.load_jsonl(root/'predictions.jsonl')
fps=s['performance']['infer_fps'];speed=min(25,1+24*(max(fps,1)-1)/49)
result={'output_dir':str(root),'variant':sys.argv[2],'decoder':sys.argv[3],'performance':s['performance'],'speed_score_25':speed,
        'default':b.eval_dataset(pred,gt,vids,False),'strict':b.eval_dataset(pred,gt,vids,True)}
for k in ['default','strict']:result[k]['estimated_total_100']=result[k]['effect_score_75']+speed
(root/'verified_scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
pathlib.Path('/participant/codex_bb/latest_'+sys.argv[2]+'_'+sys.argv[3]+'.txt').write_text(str(root)+'\n')
print('VERIFIED_RESULT',json.dumps({k:v for k,v in result.items() if k not in ['default','strict']}),flush=True)
for k in ['default','strict']:print(k,{n:result[k][n] for n in ['idf1','mota','fn','fp','idsw','effect_score_75','estimated_total_100']},flush=True)
PY
