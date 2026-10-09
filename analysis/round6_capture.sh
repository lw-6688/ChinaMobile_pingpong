set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
PY=/opt/conda/envs/conda_env/bin/python3
if ! "$PY" -c 'import torch;assert torch.cuda.is_available();torch.zeros(1,device="cuda")'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
"$PY" - <<'PY'
from pathlib import Path
import shutil
r=Path('/participant')
for task,group in [('basketball','bb'),('pingpang','pp')]:
 (r/f'codex_{group}/round6').mkdir(exist_ok=True)
 dst=r/f'round6_{group}_capture';assert not dst.exists();shutil.copytree(r/task/'participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copy2(dst/'solution.py',dst/'sequence_solution.py')
 if group=='bb':
  source='''from pathlib import Path
import numpy as np
from .sequence_solution import Solution as Parent
class Solution(Parent):
 def prepare(self,context):
  super().prepare(context);self.output=Path(context.output_dir);self.index=0;context.info['diagnostic_visual_capture']=True
 def finish_video(self,meta):
  np.savez_compressed(self.output/f'visual_capture_{self.index:02d}.npz',frames=np.concatenate(self.frames),dets=np.concatenate(self.boxes),embeddings=np.concatenate(self.appearance),non_game_probability=np.array(self.probability),video_id=np.array(meta.video_id));self.index+=1
  return super().finish_video(meta)
'''
 else:
  source='''from pathlib import Path
import json
from .sequence_solution import Solution as Parent
class Solution(Parent):
 def prepare(self,context):
  super().prepare(context);self.output=Path(context.output_dir);self.index=0;context.info['diagnostic_visual_capture']=True
 def finish_video(self,meta):
  result=super().finish_video(meta)
  (self.output/f'trajectory_{self.index:02d}.json').write_text(json.dumps({'video_id':meta.video_id,'width':meta.width,'height':meta.height,'trajectory':self.trajectory,'table_boxes':self.table_boxes},default=lambda value:value.tolist()),encoding='utf-8');self.index+=1
  return result
'''
 (dst/'solution.py').write_text(source,encoding='utf-8')
PY
BB=$(mktemp -d /participant/codex_bb/runs/round6-capture-XXXXXXXX)
cp -a /participant/codex_bb/train_player_v1/new_detector/trt_cache "$BB/trt_cache"
export PYTHONPATH=/participant:/participant/basketball
"$PY" /participant/basketball/run.py --input /participant/basketball/public_data --output "$BB" --solution round6_bb_capture.solution:Solution --decoder gpu
printf '%s\n' "$BB" > /participant/codex_bb/latest_round6_capture.txt
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round6_capture.txt
trap 'cp /participant/codex_pp/latest_before_round6_capture.txt /participant/codex_pp/latest_verified_run.txt' EXIT
CODEX_SOLUTION=round6_pp_capture.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round6_capture.txt
