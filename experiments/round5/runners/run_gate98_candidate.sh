set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import numpy as np,json,shutil
root=Path('/participant/codex_bb');data=np.load(root/'round5/held_out_scene_gate.npz');prob=data['probability'];labels=data['labels'];threshold=float(np.quantile(prob[labels==1],.98))
record={'source':'same 6 held-out official training games only; public unused','frames':len(prob),'threshold':threshold,'target_game_recall':.98,'game_recall':float(np.mean(prob[labels==1]<=threshold)),'non_game_recall':float(np.mean(prob[labels==0]>threshold)),'ensemble':'mean of original and reflected scene probabilities'}
(root/'round5/scene_gate98_calibration.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
candidate=Path('/participant/round5_bb_gate98');assert not candidate.exists();shutil.copytree('/participant/round5_bb_half2',candidate,ignore=shutil.ignore_patterns('__pycache__'))
p=candidate/'configs/sequence.json';options=json.loads(p.read_text(encoding='utf-8'));options['scene_threshold']=threshold;p.write_text(json.dumps(options,indent=2),encoding='utf-8')
print('SCENE_GATE98_HELD_OUT_CALIBRATION',json.dumps(record),flush=True)
PY
ROUND2_SOLUTION=round5_bb_gate98.solution:Solution ROUND2_POINTER=latest_round5_gate98.txt bash /participant/codex_bb/run_round5_basketball.sh
