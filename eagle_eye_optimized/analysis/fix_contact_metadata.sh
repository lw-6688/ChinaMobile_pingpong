set -euo pipefail
export PYTHONUTF8=1
export PYTHONPATH=/participant:/participant/pingpang
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import importlib,json,types,py_compile
for name in ['smooth95','smooth90','speed_only','noise95']:
    p=Path('/participant')/('round6_pp_'+name)/'solution.py'
    s=p.read_text(encoding='utf-8');assert 'video_meta["width"] / 1920' in s
    p.write_text(s.replace('video_meta["width"] / 1920','video_meta.width / 1920'),encoding='utf-8')
    py_compile.compile(str(p),doraise=True)
    module=importlib.import_module('round6_pp_'+name+'.solution')
    solution=module.Solution();solution.detector=types.SimpleNamespace(flush=lambda:[])
    solution.trajectory=[];solution.table_boxes=[]
    solution.motion_params=json.loads((p.parent/'configs/contact.json').read_text())
    assert solution.finish_video(types.SimpleNamespace(width=1920))==[]
    print('METADATA_FINISH_INTEGRATION_PASSED',name)
PY
