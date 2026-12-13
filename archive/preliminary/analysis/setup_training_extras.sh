set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export PYTHONPATH=/participant/codex_bb/training_tools/vendor
export YOLO_AUTOINSTALL=false
"$PY" - <<'PY'
import importlib.util,subprocess,sys,json,pathlib,importlib.metadata
extras={'matplotlib':'matplotlib==3.8.4','contourpy':'contourpy==1.2.1','cycler':'cycler==0.12.1',
        'fontTools':'fonttools==4.53.1','kiwisolver':'kiwisolver==1.4.5','pyparsing':'pyparsing==3.1.2',
        'dateutil':'python-dateutil==2.9.0.post0','six':'six==1.16.0','polars':'polars==1.8.2'}
missing=[package for module,package in extras.items() if importlib.util.find_spec(module) is None]
print('ISOLATED_EXTRA_PACKAGES',missing,flush=True)
if missing:subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target','/participant/codex_bb/training_tools/vendor',*missing],check=True)
import matplotlib,polars
from ultralytics import YOLO
before=json.loads(pathlib.Path('/participant/codex_bb/training_tools/base_versions.json').read_text())
assert before=={n:importlib.metadata.version(n) for n in before}
print('EXTRAS_IMPORT_OK; BASE_VERSIONS_UNCHANGED')
PY
