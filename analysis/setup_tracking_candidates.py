from pathlib import Path
import remote_access as r
ROOT=Path(__file__).resolve().parent
client=r.connect()
try:
    with client.open_sftp() as sftp:
        for name in ['reid_v1','reid_v2','camera_v1','player_v1','player_reid_v1','player_reid_v2']:
            for p in (ROOT/'basketball_candidates'/name).glob('*.py'):
                r.upload(sftp,p,'/participant/codex_bb/'+name+'/'+p.name)
        r.upload(sftp,ROOT/'run_bb_eval.sh','/participant/codex_bb/run_bb_eval.sh')
    code=r.execute(client,"""/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,shutil
root=Path('/participant/codex_bb')
summary=json.loads((root/'train_reid_v1/summary.json').read_text())
threshold=summary['best_metrics']['cosine_threshold_at_1pct_false_match']
conservative=json.loads((root/'train_reid_v1/conservative_calibration.json').read_text())['calibration']['0.001']['threshold']
for name in ['reid_v1','reid_v2','camera_v1','player_v1','player_reid_v1','player_reid_v2']:
    target=root/name;weights=target/'weights';weights.mkdir(exist_ok=True)
    for p in (root/'gate_buffered/weights').iterdir():
        if p.is_file():shutil.copy2(p,weights/p.name)
    if 'reid' in name:
        shutil.copy2(root/'train_reid_v1/reid_v1.onnx',weights/'reid_v1.onnx')
        config=target/'configs';config.mkdir(exist_ok=True)
        (config/'reid.json').write_text(json.dumps({'threshold':conservative if name.endswith('v2') else threshold,'source':'held-out official training games, not public GT'},indent=2))
    if name.startswith('player'):
        model=root/'train_player_v1/player_v1.onnx'
        if model.exists():shutil.copy2(model,weights/'player.onnx')
    print('TRACKING_CANDIDATE_PREPARED',name)
PY""",60)
    assert code==0
finally:client.close()
