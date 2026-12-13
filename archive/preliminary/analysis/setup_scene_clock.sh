set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil,json
r=Path('/participant')
for name,reset in [('round6_bb_clock',False),('round6_bb_reset',True)]:
 dst=r/name;assert not dst.exists();shutil.copytree(r/'basketball/participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copy2(r/'codex_bb/round6/scene_sequence_tracker.py',dst/'scene_sequence_tracker.py')
 p=dst/'solution.py';s=p.read_text(encoding='utf-8').replace('from .sequence_tracker import track_sequence','from .scene_sequence_tracker import track_sequence').replace("context.info['association']='video_level_geometry_and_appearance'","context.info['association']='scene_aware_active_time_stitch'\n        context.info['reset_after_pause']="+str(reset));p.write_text(s,encoding='utf-8')
 p=dst/'configs/sequence.json';d=json.loads(p.read_text(encoding='utf-8'));d.update(active_time_stitch=True,reset_after_pause=reset);p.write_text(json.dumps(d,indent=2),encoding='utf-8')
print('SCENE_AWARE_CLOCK_CANDIDATES_READY',flush=True)
PY
