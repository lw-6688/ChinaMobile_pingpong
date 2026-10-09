from pathlib import Path
import remote_access as r
client=r.connect()
try:
    with client.open_sftp() as s:
        r.upload(s,Path(__file__).resolve().parent/'calibrate_reid_cpu.py','/participant/codex_bb/calibrate_reid_cpu.py')
    assert r.execute(client,"""export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 /participant/codex_bb/calibrate_reid_cpu.py --model train_reid_v2
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,shutil
root=Path('/participant/codex_bb')
cal=json.loads((root/'train_reid_v2/conservative_calibration.json').read_text(encoding='utf-8'))
for name,base in [('reid_v3','reid_v2'),('player_reid_v3','player_reid_v2')]:
    dst=root/name;dst.mkdir(exist_ok=True)
    for p in (root/base).glob('*.py'):shutil.copy2(p,dst/p.name)
    (dst/'weights').mkdir(exist_ok=True)
    for p in (root/base/'weights').iterdir():
        if p.is_file():shutil.copy2(p,dst/'weights'/p.name)
    shutil.copy2(root/'train_reid_v2/reid_v1.onnx',dst/'weights/reid_v1.onnx')
    (dst/'configs').mkdir(exist_ok=True)
    (dst/'configs/reid.json').write_text(json.dumps({'threshold':cal['calibration']['0.001']['threshold'],'source':'held-out official training games; conservative reactivation only'},indent=2))
    print('STRONGER_REID_CANDIDATE_PREPARED',name)
PY""",120)==0
finally:client.close()
