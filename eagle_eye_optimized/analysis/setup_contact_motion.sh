set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil,json,py_compile
root=Path('/participant');cal=json.loads((root/'codex_pp/round6/contact_motion_calibration.json').read_text())
for name,q in [('smooth95',.95),('smooth90',.9),('speed_only',None),('noise95',.95)]:
    dst=root/('round6_pp_'+name)
    assert not dst.exists()
    shutil.copytree(root/'pingpang/participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(root/'codex_pp/round6/contact_motion_events.py',dst/'contact_motion_events.py')
    params={'minimum_side_speed':cal['minimum_side_speed_1920'],
            'max_motion_ratio':cal['smoothness_quantiles'][str(q)] if q is not None else 1.,'motion_noise':0.}
    if name=='noise95':params.update(motion_noise=cal['ball_radius_1920'],max_motion_ratio=cal['noise_aware_quantiles']['0.95'])
    params['calibration_source']='source-disjoint official training validation ball geometry'
    (dst/'configs/contact.json').write_text(json.dumps(params,indent=2),encoding='utf-8')
    p=dst/'solution.py';s=p.read_text()
    s=s.replace('from .landing_events import detect_events','from .contact_motion_events import detect_events')
    s=s.replace('self.trajectory = []\n        self.table_boxes = []\n        context.info',
        'self.trajectory = []\n        self.table_boxes = []\n        self.motion_params = json.loads((Path(__file__).resolve().parent / "configs" / "contact.json").read_text(encoding="utf-8"))\n        context.info',1)
    s=s.replace('"projected_velocity_change"','"source_calibrated_continuous_flight_contact"')
    s=s.replace('events = detect_events(self.trajectory)',
        'params = dict(self.motion_params)\n        scale = video_meta.width / 1920\n        params["minimum_side_speed"] *= scale\n        params["motion_noise"] *= scale\n        events = detect_events(self.trajectory, params)')
    assert 'source_calibrated_continuous_flight_contact' in s and 'self.motion_params = ' in s
    p.write_text(s,encoding='utf-8');py_compile.compile(str(p),doraise=True)
    print('MOTION_CANDIDATE_READY',str(dst),params)
PY
