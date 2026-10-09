set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" /participant/basketball/integrity.py --verify
"$PY" /participant/pingpang/integrity.py --verify
"$PY" - <<'PY'
import pathlib,hashlib,json,zipfile,datetime,subprocess
root=pathlib.Path('/participant');art=root/'codex_bb/artifacts';art.mkdir(exist_ok=True)
bb=pathlib.Path((root/'codex_bb/latest_active_gpu.txt').read_text().strip())
pp=pathlib.Path((root/'codex_pp/latest_verified_run.txt').read_text().strip())
report={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'results':{},'files':{}}
for task,run in [('basketball',bb),('pingpang',pp)]:
    s=json.loads((run/'run_status.json').read_text())
    assert s['status']=='ok' and s['validation']['n_errors']==0 and all(v['status']=='ok' for v in s['videos'])
    assert s['solution_info']['backend']=='tensorrt_cached' and s['performance']['infer_fps']>50
    score=json.loads((run/('verified_scores.json' if task=='basketball' else 'score.json')).read_text())
    report['results'][task]={'run_dir':str(run),'performance':s['performance'],'score':score}
zip_path=art/'contest_participants_20261009.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for task in ['pingpang','basketball']:
        source=root/task/'participant'
        for p in sorted(source.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith(('.pyc','.codex-deploy')):
                rel='participant/'+str(p.relative_to(root))
                archive.write(p,rel)
                report['files'][rel]=hashlib.sha256(p.read_bytes()).hexdigest()
    archive.writestr('codex_manifest.json',json.dumps(report,ensure_ascii=False,indent=2))
with zipfile.ZipFile(zip_path) as archive:assert archive.testzip() is None
report['archive_sha256']=hashlib.sha256(zip_path.read_bytes()).hexdigest()
(art/'verified_takeover.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
print('PACKAGE_VALIDATED',str(zip_path),zip_path.stat().st_size,report['archive_sha256'])
print('FINAL_GPU',p.returncode,p.stdout.strip(),p.stderr.strip())
print('PUBLIC_VALIDATION_ONLY_NOT_A_PLATFORM_SUBMISSION')
PY
