set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil,json,py_compile
root=Path('/participant')
for name in ['edges','global']:
    dst=root/('round7_bb_'+name);assert not dst.exists()
    shutil.copytree(root/'basketball/participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(root/'codex_bb/round7/robust_sequence_tracker.py',dst/'robust_sequence_tracker.py')
    p=dst/'solution.py';s=p.read_text().replace('from .scene_sequence_tracker import track_sequence','from .robust_sequence_tracker import track_sequence')
    s=s.replace("'scene_aware_active_time_stitch'","'robust_visual_prototype_active_time_stitch'")
    p.write_text(s,encoding='utf-8');py_compile.compile(str(p),doraise=True)
cal=json.loads((root/'codex_pp/round7/ballistic_calibration.json').read_text())
for name,n in [('rescue4',4),('rescue5',5),('axis_rescue4',4)]:
    dst=root/('round7_pp_'+name);assert not dst.exists()
    shutil.copytree(root/'pingpang/participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(root/'codex_pp/round7/ballistic_contact_events.py',dst/'ballistic_contact_events.py')
    p=dst/'configs/contact.json';opts=json.loads(p.read_text())
    opts.update(flight_points=n,flight_residual=cal['quadratic_residuals'][str(n)]['quantiles']['0.95'],require_long_flight=False,vertical_impulse_gate=name.startswith('axis_'))
    p.write_text(json.dumps(opts,indent=2),encoding='utf-8')
    p=dst/'solution.py';s=p.read_text().replace('from .contact_motion_events import detect_events','from .ballistic_contact_events import detect_events')
    s=s.replace('source_calibrated_continuous_flight_contact','source_calibrated_quadratic_flight_rescue')
    s=s.replace('params["motion_noise"] *= scale','params["motion_noise"] *= scale\n        params["flight_residual"] *= scale')
    p.write_text(s,encoding='utf-8');py_compile.compile(str(p),doraise=True)
print('ROUND7_FIVE_COMPLETE_CANDIDATES_READY',flush=True)
PY
export PYTHONPATH=/participant:/participant/basketball
/opt/conda/envs/conda_env/bin/python3 /participant/codex_bb/round7/calibrate_robust_identity.py
