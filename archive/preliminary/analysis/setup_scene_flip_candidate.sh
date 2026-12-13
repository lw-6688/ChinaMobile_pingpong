set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import json,shutil
src=Path('/participant/round3_bb_online2');dst=Path('/participant/round3_bb_scene_flip')
assert not dst.exists();shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
p=dst/'solution.py';text=p.read_text(encoding='utf-8')
old="self.probability.append(float(self._clf.run(None,{self._clf_in:image})[0][0,0]))"
new="probability=float(self._clf.run(None,{self._clf_in:image})[0][0,0])\n        reflected=float(self._clf.run(None,{self._clf_in:np.ascontiguousarray(image[...,::-1])})[0][0,0])\n        self.probability.append((probability+reflected)/2)"
assert old in text;text=text.replace(old,new)
text=text.replace("context.info['scene_threshold_source']='held_out_training_games'","context.info['scene_threshold_source']='held_out_training_games'\n        context.info['scene_inference']='every_frame_original_and_horizontal_flip_mean'\n        context.info['online_appearance_weight']=self.options['online_weight']\n        context.info['appearance_stride']=2")
p.write_text(text,encoding='utf-8')
options=json.loads((dst/'configs/sequence.json').read_text(encoding='utf-8'))
options['scene_threshold']=json.loads(Path('/participant/codex_bb/round3/scene_flip_calibration.json').read_text(encoding='utf-8'))['threshold']
options['scene_ensemble']='horizontal_flip_mean'
(dst/'configs/sequence.json').write_text(json.dumps(options,indent=2),encoding='utf-8')
print('CALIBRATED_SCENE_ENSEMBLE_CANDIDATE_READY',flush=True)
PY
ROUND2_SOLUTION=round3_bb_scene_flip.solution:Solution ROUND2_POINTER=latest_round3_candidate.txt bash /participant/codex_bb/run_round3_basketball.sh
cp /participant/codex_bb/latest_round3_candidate.txt /participant/codex_bb/latest_round3_scene_flip.txt
