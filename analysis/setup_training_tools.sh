set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
ROOT=/participant/codex_bb/training_tools
mkdir -p "$ROOT"
export YOLO_AUTOINSTALL=false
"$PY" - <<'PY'
import importlib.metadata,json,pathlib
names=['torch','numpy','onnxruntime-gpu','tensorrt','onnx','torchvision']
versions={n:importlib.metadata.version(n) for n in names}
p=pathlib.Path('/participant/codex_bb/training_tools/base_versions.json')
if p.exists():assert json.loads(p.read_text())==versions,'Base environment changed'
else:p.write_text(json.dumps(versions,indent=2))
print('BASE_VERSIONS',versions)
PY
"$PY" -m pip install --no-deps --target "$ROOT/vendor" ultralytics==8.4.131 ultralytics-thop==2.0.18 > "$ROOT/install.log" 2>&1
export PYTHONPATH="$ROOT/vendor"
"$PY" - <<'PY'
import importlib.util,importlib.metadata,json,pathlib
for n in ['torch','numpy','onnxruntime','tensorrt','onnx','torchvision']:
    origin=importlib.util.find_spec(n).origin
    assert '/training_tools/vendor/' not in origin,(n,origin)
import ultralytics
from ultralytics import YOLO
print('ISOLATED_TRAINING_TOOLS',ultralytics.__version__,ultralytics.__file__)
print('CHECKED_IMPORT_YOLO',YOLO)
PY
