set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,shutil
root=Path('/participant/codex_bb');metrics=json.loads((root/'train_player_v1/new_detector/metrics.json').read_text())
confidence=metrics['calibrated_confidence']
for name,base,calibrate,scene in [('player_v2','player_v1',True,False),('player_scene_v1','player_v1',False,True),
                                 ('player_scene_v2','player_v1',True,True),('player_reid_v4','player_reid_v3',True,False)]:
    dst=root/name;dst.mkdir(exist_ok=True)
    for p in (root/base).glob('*.py'):shutil.copy2(p,dst/p.name)
    for sub in ['weights','configs']:
        d=dst/sub;d.mkdir(exist_ok=True)
        p=root/base/sub
        if p.exists():
            for f in p.iterdir():
                if f.is_file():shutil.copy2(f,d/f.name)
    if calibrate:
        code=(dst/'solution.py').read_text(encoding='utf-8')
        # Constants come from held-out training validation, never from input video identities or public answers.
        code=code.replace('layout="e2e", input_buffer=',f'layout="e2e", conf_th={confidence!r}, input_buffer=')
        code=code.replace('self.tracker = IoUTracker()',f'self.tracker = IoUTracker(high_th={confidence!r})')
        code=code.replace('self.tracker = AppearanceTracker(self._reid_threshold)',
                          f'self.tracker = AppearanceTracker(self._reid_threshold)\n        self.tracker.high_th = {confidence!r}')
        (dst/'solution.py').write_text(code,encoding='utf-8')
        (dst/'configs/detector.json').write_text(json.dumps({'confidence':confidence,'new_track_confidence':confidence,'source':'6 held-out official training games; no public tuning'},indent=2))
    if scene:shutil.copy2(root/'train_scene_v3/scene_v3.onnx',dst/'weights/clf.onnx')
    print('CALIBRATED_CANDIDATE_READY',name,confidence if calibrate else .35)
PY
