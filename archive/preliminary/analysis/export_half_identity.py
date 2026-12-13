"""Export the verified identity checkpoint with half convolution and float normalization."""
from pathlib import Path
import sys,json,hashlib,torch,numpy as np,onnxruntime as ort
sys.path.insert(0,'/participant/codex_bb')
from train_reid_resnet18_192 import PlayerModel
root=Path('/participant/codex_bb');out=root/'round5';out.mkdir(exist_ok=True)
checkpoint=root/'train_reid_resnet18_192/best.pt'
state=torch.load(checkpoint,map_location='cpu');model=PlayerModel(state['info']['training_identities'],False)
model.load_state_dict(state['model']);model.cuda().half().eval()
class HalfExport(torch.nn.Module):
 def __init__(self,m):super().__init__();self.m=m
 def forward(self,x):
  value=self.m.neck(self.m.pool(self.m.features(x)).flatten(1)).float()
  return torch.nn.functional.normalize(value,dim=1)
export=HalfExport(model).eval();torch.manual_seed(2026);x=torch.randn(16,3,192,96,device='cuda',dtype=torch.float16)
p=out/'reid_resnet18_half.onnx'
torch.onnx.export(export,x,str(p),input_names=['images'],output_names=['features'],opset_version=13,dynamic_axes={'images':{0:'batch'},'features':{0:'batch'}})
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
session=ort.InferenceSession(str(p),sess_options=opts,providers=[('CUDAExecutionProvider',{'device_id':0}),'CPUExecutionProvider'])
assert session.get_providers()[0]=='CUDAExecutionProvider'
with torch.inference_mode():expected=export(x).cpu().numpy()
actual=session.run(None,{'images':x.cpu().numpy()})[0]
assert actual.dtype==np.float32 and np.allclose(expected,actual,atol=.002,rtol=.005)
record={'source_checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'best_epoch':state['epoch']+1,'onnx_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'onnx_bytes':p.stat().st_size,'input':'float16','normalization_and_output':'float32','max_torch_ort_absolute_error':float(np.max(np.abs(expected-actual))),'torch_ort_verified':True,'added_training_data':False}
(out/'half_export.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print('HALF_IDENTITY_EXPORT_VERIFIED',json.dumps(record),flush=True)
