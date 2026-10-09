set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" /participant/pingpang/integrity.py --verify
"$PY" /participant/basketball/integrity.py --verify
CODEX_SOLUTION=participant.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
CODEX_BB_VARIANT=active CODEX_BB_DECODER=gpu bash /participant/codex_bb/run_bb_eval.sh
"$PY" - <<'PY'
import pathlib,json,datetime
root=pathlib.Path('/participant')
pp=pathlib.Path((root/'codex_pp/latest_verified_run.txt').read_text().strip())
bb=pathlib.Path((root/'codex_bb/latest_active_gpu.txt').read_text().strip())
ps=json.loads((pp/'run_status.json').read_text());pe=json.loads((pp/'score.json').read_text())
bs=json.loads((bb/'run_status.json').read_text());be=json.loads((bb/'verified_scores.json').read_text())
for status in [ps,bs]:
    assert status['status']=='ok' and status['validation']['n_errors']==0
    assert all(v['status']=='ok' for v in status['videos'])
def speed(fps):return min(25,1+24*(max(fps,1)-1)/49)
pfps=ps['performance']['infer_fps'];bfps=bs['performance']['infer_fps']
report={'evaluated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'scope':'public local evaluation; separate task rankings; no platform submission',
    'pingpang':{'run_dir':str(pp),'effect_75':pe['effect_score_75_exact'],'fps':pfps,'speed_25':speed(pfps),'total_100':pe['effect_score_75_exact']+speed(pfps)},
    'basketball':{'run_dir':str(bb),'default_effect_75':be['default']['effect_score_75'],'strict_effect_75':be['strict']['effect_score_75'],
                  'fps':bfps,'speed_25':speed(bfps),'default_total_100':be['default']['effect_score_75']+speed(bfps),'strict_total_100':be['strict']['effect_score_75']+speed(bfps)}}
(root/'codex_bb/artifacts/score_after_reboot.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('FINAL_CURRENT_SCORE',json.dumps(report,ensure_ascii=False),flush=True)
PY
