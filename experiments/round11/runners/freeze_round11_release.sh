set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 /participant/pingpang/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 /participant/basketball/integrity.py --verify
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import datetime,hashlib,json,torch,zipfile
root=Path('/participant');stage=root/'small_changes_round11';out=stage/'release';out.mkdir(exist_ok=True)
previous=json.loads((root/'small_changes_round10/release/verified_round10.json').read_text())
adopted=json.loads((stage/'adopted_candidate.json').read_text());expected=adopted['score']['predictions_sha256']
runs=[]
for variant in ['formal','repeat']:
    run=Path((stage/f'r11_bb_{variant}_run.txt').read_text().strip());score=json.loads((run/'verified_scores.json').read_text());status=json.loads((run/'run_status.json').read_text())
    assert score['predictions_sha256']==expected and status['status']=='ok' and status['validation']['n_errors']==0
    assert status['totals']['frames']==1500 and status['totals']['videos']==2 and status['totals']['cpu_fallback']==0
    assert score['estimated_total_100']>previous['results']['basketball']['estimated_total_100']
    assert score['solution']=='participant.solution:Solution' and all(score['gpu_active_samples'][str(i)]>0 for i in range(2))
    runs.append(score)
chosen=min(runs,key=lambda score:score['performance']['infer_fps']);status=json.loads((Path(chosen['output_dir'])/'run_status.json').read_text())
report={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'round11_bounded_scene_continuation','representative_run_rule':'slower of two complete formal repetitions; unchanged pingpang reuses verified round8 measurements',
    'formal_repetitions':{'pingpang':previous['formal_repetitions']['pingpang'],'basketball':{'complete_runs':runs,'predictions_identical':True,'selected_run':chosen}},
    'results':{'pingpang':previous['results']['pingpang'],'basketball':{'run_dir':chosen['output_dir'],'performance':chosen['performance'],'score':chosen['score'],'precision_score_75':chosen['precision_score_75'],'speed_score_25':chosen['speed_score_25'],'estimated_total_100':chosen['estimated_total_100'],'solution_info':status['solution_info']}},
    'training':adopted['training'],'adopted_candidate':adopted['name'],'original_model_anchor_retained':True,'files':{},'changed_files':[],'submission_type':'participant code and weights patch; not a platform submission'}
assert torch.cuda.device_count()==2
report['actual_two_gpu_compute']=[torch.arange(16,device=f'cuda:{i}').square().sum().item() for i in range(2)];assert report['actual_two_gpu_compute']==[1240,1240]
archive=out/'contest_participants_round11_20261011.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as output:
    for task in ['pingpang','basketball']:
        for path in sorted((root/task/'participant').rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or path.name=='.gitkeep':continue
            assert path.suffix in {'.py','.onnx','.json','.md'}
            name='participant/'+str(path.relative_to(root));digest=hashlib.sha256(path.read_bytes()).hexdigest();report['files'][name]=digest;output.write(path,name)
            if digest!=previous['files'][name]:report['changed_files'].append(name)
    assert set(report['files'])==set(previous['files']) and len(report['files'])==38
    assert sorted(report['changed_files'])==['participant/basketball/participant/configs/sequence.json','participant/basketball/participant/weights/clf.onnx']
    assert report['files']['participant/basketball/participant/weights/clf.onnx']==adopted['training']['onnx_sha256']
    output.writestr('manifest.json',json.dumps(report,ensure_ascii=False,indent=2))
with zipfile.ZipFile(archive) as check:assert check.testzip() is None
report['archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest();report['archive_bytes']=archive.stat().st_size
(out/'verified_round11.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('ROUND11_RELEASE_FROZEN',report['results']['basketball']['estimated_total_100'],chosen['performance']['infer_fps'],report['archive_bytes'],report['archive_sha256'],flush=True)
PY
