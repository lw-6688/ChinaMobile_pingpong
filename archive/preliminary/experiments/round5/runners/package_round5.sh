set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
"$PY" - <<'PY'
import pathlib,hashlib,json,zipfile,datetime
root=pathlib.Path('/participant');art=root/'codex_bb/artifacts';art.mkdir(exist_ok=True)
bb=pathlib.Path((root/'codex_bb/latest_active_gpu.txt').read_text(encoding='utf-8').strip())
pp=pathlib.Path((root/'codex_pp/latest_verified_run.txt').read_text(encoding='utf-8').strip())
repeats=json.loads((root/'codex_bb/round5/final_repeats.json').read_text(encoding='utf-8'))
report={'formal_repetitions':repeats,'representative_run_rule':'slower of two complete formal repetitions','created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'results':{},'files':{},'submission_type':'participant code and weights patch; not a Docker image or platform submission'}
for task,run,nvideos,nframes in [('basketball',bb,2,1500),('pingpang',pp,15,2109)]:
    s=json.loads((run/'run_status.json').read_text(encoding='utf-8'))
    assert s['status']=='ok' and s['validation']['n_errors']==0 and len(s['videos'])==nvideos and all(v['status']=='ok' for v in s['videos'])
    assert s['totals']['frames']==nframes and s['solution_info']['backend']=='tensorrt_cached' and s['performance']['infer_fps']>=1
    assert s['solution_info'].get('table_filter',False) if task=='pingpang' else True
    score=json.loads((run/('verified_scores.json' if task=='basketball' else 'score.json')).read_text(encoding='utf-8'))
    speed=min(25,1+24*(s['performance']['infer_fps']-1)/49)
    precision=score['strict']['effect_score_75'] if task=='basketball' else score['effect_score_75']
    assert precision>0 and speed>0
    report['results'][task]={'run_dir':str(run),'performance':s['performance'],'score':score,'solution_info':s['solution_info'],'speed_score_25':speed,'estimated_total_100':precision+speed}
zip_path=art/'contest_participants_round5_20261009.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for task in ['pingpang','basketball']:
        source=root/task/'participant'
        for p in sorted(source.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='.gitkeep' and not p.name.endswith(('.pyc','.codex-deploy','.codex-stage','.bak')):
                assert p.suffix in {'.py','.onnx','.json','.md'},'Unexpected submission artifact: '+str(p)
                rel='participant/'+str(p.relative_to(root))
                archive.write(p,rel);report['files'][rel]=hashlib.sha256(p.read_bytes()).hexdigest()
    archive.writestr('manifest.json',json.dumps(report,ensure_ascii=False,indent=2))
with zipfile.ZipFile(zip_path) as archive:assert archive.testzip() is None
report['archive_sha256']=hashlib.sha256(zip_path.read_bytes()).hexdigest();report['archive_bytes']=zip_path.stat().st_size
(art/'verified_round5.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('ROUND5_PACKAGE_VALIDATED',str(zip_path),report['archive_bytes'],report['archive_sha256'],flush=True)
print('PUBLIC_VALIDATION_ONLY_NOT_A_PLATFORM_SUBMISSION',flush=True)
PY
