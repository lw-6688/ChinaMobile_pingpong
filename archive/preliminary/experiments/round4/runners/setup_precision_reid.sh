set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil,json
root=Path('/participant/codex_bb');(root/'round4').mkdir(exist_ok=True)
for name,mode in [('round4_bb_resnet_cpu','cpu'),('round4_bb_resnet_gpu','cuda'),('round4_bb_ensemble','ensemble')]:
 dst=Path('/participant')/name;assert not dst.exists();shutil.copytree('/participant/basketball/participant',dst,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copy2(root/'precision_reid_encoder.py',dst/'precision_reid_encoder.py')
 shutil.copy2(root/'train_reid_resnet18_192/reid_resnet18.onnx',dst/'weights/reid_large.onnx')
 p=dst/'solution.py';text=p.read_text(encoding='utf-8').replace('from .reid_encoder import Encoder','from .precision_reid_encoder import Encoder')
 original="self.encoder=Encoder(directory/'weights/reid.onnx')"
 replacement="self.encoder=Encoder(directory/'weights/reid_large.onnx',device='"+('cpu' if mode=='cpu' else 'cuda')+"'"+( ",small_model=directory/'weights/reid.onnx'" if mode=='ensemble' else '')+")"
 assert original in text;text=text.replace(original,replacement).replace('(len(boxes),576)','(len(boxes),self.encoder.dim)')
 text=text.replace("context.info['appearance_stride']=2","context.info['appearance_stride']=2\n        context.info['appearance_model']='resnet18_192'\n        context.info['appearance_device']='"+mode+"'")
 p.write_text(text,encoding='utf-8')
print('LARGER_AND_ENSEMBLED_APPEARANCE_CANDIDATES_READY',flush=True)
PY
