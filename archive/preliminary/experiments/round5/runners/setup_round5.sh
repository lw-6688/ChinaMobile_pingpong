set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
if ! /opt/conda/envs/conda_env/bin/python3 -c 'import torch;assert torch.cuda.is_available();torch.zeros(1,device="cuda")'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
/opt/conda/envs/conda_env/bin/python3 /participant/codex_bb/export_half_identity.py
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil,json
root=Path('/participant')
for name,stride,flip in [('round5_bb_half2',2,False),('round5_bb_half1',1,False),('round5_bb_halfflip',2,True)]:
 dst=root/name;assert not dst.exists();shutil.copytree(root/'basketball/participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copy2(root/'codex_bb/half_reid_encoder.py',dst/'half_reid_encoder.py');shutil.copy2(root/'codex_bb/round5/reid_resnet18_half.onnx',dst/'weights/reid_half.onnx')
 p=dst/'solution.py';s=p.read_text(encoding='utf-8').replace('from .precision_reid_encoder import Encoder','from .half_reid_encoder import Encoder').replace("Encoder(directory/'weights/reid_large.onnx',device='cuda')","Encoder(directory/'weights/reid_half.onnx',flip="+str(flip)+")").replace('if fid%2==0','if fid%'+str(stride)+'==0').replace("context.info['appearance_stride']=2","context.info['appearance_stride']="+str(stride)).replace("context.info['appearance_model']='resnet18_192'","context.info['appearance_model']='resnet18_192_half'\n        context.info['appearance_flip']="+str(flip))
 p.write_text(s,encoding='utf-8')
(root/'codex_pp/round5').mkdir(exist_ok=True)
for mode in ['mean','geometric']:
 dst=root/('round5_pp_heat_'+mode);assert not dst.exists();shutil.copytree(root/'pingpang/participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copy2(root/'codex_pp/round5/heat_ensemble_ball_detector.py',dst/'heat_ensemble_ball_detector.py')
 p=dst/'solution.py';s=p.read_text(encoding='utf-8').replace('from .flip_ball_vote_detector import FlipBallDetector as VotingBallDetector','from .heat_ensemble_ball_detector import HeatEnsembleBallDetector as VotingBallDetector').replace('self.trajectory = []','self.detector.combine_mode="'+mode+'"\n        self.trajectory = []').replace('reliable_middle_with_original_and_reflected_gap_votes','original_reflected_heat_'+mode+'_then_temporal_gap_fill');p.write_text(s,encoding='utf-8')
print('ROUND5_FIVE_CANDIDATES_READY',flush=True)
PY
