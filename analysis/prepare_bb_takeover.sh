set -euo pipefail
python3 - <<'PY'
import pathlib,hashlib,json,shutil,datetime
root=pathlib.Path('/participant/codex_bb')
manifest=json.loads((root/'manifest.json').read_text())
active=pathlib.Path('/participant/basketball/participant')
assert hashlib.sha256((active/'weights/player.onnx').read_bytes()).hexdigest()==manifest['reference_player_sha256'],'Player model differs from official archive'
backup=root/'backup/opencode_v2_20261009'
if not backup.exists():
    shutil.copytree(active,backup,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2('/participant/tools/bb/clf.onnx',backup/'weights/clf.onnx')
    hashes={str(p.relative_to(backup)):hashlib.sha256(p.read_bytes()).hexdigest() for p in backup.rglob('*') if p.is_file()}
    (root/'backup/manifest.json').write_text(json.dumps({'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':hashes},indent=2))
for variant in ['reference','kalman','opencode_v2','gate_fast']:
    weights=root/variant/'weights'
    weights.mkdir(exist_ok=True)
    shutil.copy2(active/'weights/player.onnx',weights/'player.onnx')
(root/'weights').mkdir(exist_ok=True)
shutil.copy2('/participant/tools/bb/clf.onnx',root/'weights/clf.onnx')
(root/'runs').mkdir(exist_ok=True)
print('CURRENT_VERSION_BACKED_UP_AND_REFERENCE_WEIGHT_VERIFIED')
PY
