"""Restrict scene fine-tuning to the final convolution and classification layer."""
from pathlib import Path
import json,time,random,hashlib
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision.models import mobilenet_v3_small
ROOT=Path('/participant/small_changes_round10');DATA=ROOT/'scene_source';OUT=ROOT/'scene_finetune';OUT.mkdir(exist_ok=True)
MEAN=np.array([.485,.456,.406],np.float32);STD=np.array([.229,.224,.225],np.float32)
class Frames(Dataset):
 def __init__(self,rows,augment):self.rows=rows;self.augment=augment
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];image=cv2.imread(str(DATA/'frames'/r['file']));assert image is not None
  image=cv2.resize(image,(224,126))[:,:,::-1].astype(np.float32)/255.
  if self.augment:
   image=np.clip(image*random.uniform(.95,1.05),0,1)
   if random.random()<.5:image=image[:,::-1]
  x=np.ascontiguousarray(((image-MEAN)/STD).transpose(2,0,1))
  return torch.from_numpy(x),int(r['label'])
class Export(nn.Module):
 def __init__(self,model):super().__init__();self.model=model
 def forward(self,x):return self.model(x).softmax(1)
def evaluate(model,loader):
 model.eval();prob=[];truth=[]
 with torch.inference_mode():
  for x,y in loader:
   x=x.cuda(non_blocking=True);both=torch.cat([x,x.flip(-1)])
   values=model(both).float().softmax(1)[:,0];n=len(x)
   prob.extend(((values[:n]+values[n:])/2).cpu().tolist());truth.extend(y.tolist())
 prob=np.array(prob);truth=np.array(truth);threshold=float(np.quantile(prob[truth==1],.99))
 report={'threshold':threshold,'game_recall':float(np.mean(prob[truth==1]<=threshold)),'non_game_recall':float(np.mean(prob[truth==0]>threshold)),'non_game_correct':int(np.sum(prob[truth==0]>threshold)),'game_correct':int(np.sum(prob[truth==1]<=threshold))}
 return report,prob,truth
def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
 torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 random.seed(2030);np.random.seed(2030);torch.manual_seed(2030)
 assert torch.cuda.device_count()==2
 split=json.loads((ROOT/'training_split.json').read_text(encoding='utf-8'));mapping={r['video_id']:r['split'] for r in split['videos']}
 rows=json.loads((DATA/'labels.json').read_text(encoding='utf-8'))
 train=[r for r in rows if mapping[r['video_id']]=='train'];val=[r for r in rows if mapping[r['video_id']]=='val']
 assert len(train)==8400 and len(val)==1800
 assert not {r['video_id'].rsplit('_seg',1)[0] for r in train}&{r['video_id'].rsplit('_seg',1)[0] for r in val}
 model=mobilenet_v3_small(weights=None);model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
 checkpoint=torch.load(ROOT/'scene_original_best.pt',map_location='cpu');model.load_state_dict(checkpoint['model'])
 original={k:v.detach().clone() for k,v in model.state_dict().items()}
 for p in model.parameters():p.requires_grad_(False)
 for p in list(model.features[-1][0].parameters())+list(model.classifier[-1].parameters()):p.requires_grad_(True)
 selected={name:original[name] for name,p in model.named_parameters() if p.requires_grad}
 model.cuda();parallel=nn.DataParallel(model,device_ids=[0,1]);parallel.eval()
 loaders=[DataLoader(Frames(items,augment),batch_size=96,shuffle=augment,num_workers=4,pin_memory=True,persistent_workers=True) for items,augment in [(train,True),(val,False)]]
 baseline,p0,labels=evaluate(parallel,loaders[1]);print('SOURCE_BASELINE',json.dumps(baseline),flush=True)
 reference=np.load(ROOT/'held_out_scene_gate.npz');assert np.array_equal(labels,reference['labels'])
 baseline_difference=float(np.max(np.abs(p0-reference['probability'])));assert baseline_difference<1e-4,baseline_difference
 counts=np.bincount([int(r['label']) for r in train],minlength=2)
 criterion=nn.CrossEntropyLoss(weight=torch.tensor(len(train)/(2*counts),device='cuda',dtype=torch.float32))
 optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=0.)
 steps=0;losses=[];start=time.monotonic()
 for x,y in loaders[0]:
  x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True)
  loss=criterion(parallel(x),y);loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);optimizer.step()
  with torch.no_grad():
   for name,p in model.named_parameters():
    if name not in selected:continue
    anchor=selected[name].to(p.device);delta=p-anchor;limit=.005*max(float(torch.linalg.vector_norm(anchor)),1e-3)
    norm=float(torch.linalg.vector_norm(delta))
    if norm>limit:p.copy_(anchor+delta*(limit/norm))
  steps+=1;losses.append(float(loss));
  if steps%10==0:print('BOUNDED_UPDATE',steps,float(loss),time.monotonic()-start,flush=True)
  if steps>=40:break
 updated,p1,truth=evaluate(parallel,loaders[1]);assert np.array_equal(labels,truth)
 cpu=model.cpu();drift={};frozen=0
 for name,value in cpu.state_dict().items():
  if name in selected:
   ratio=float(torch.linalg.vector_norm(value-original[name])/max(float(torch.linalg.vector_norm(original[name])),1e-3));assert ratio<=.005001;drift[name]=ratio
  else:assert torch.equal(value,original[name]),name;frozen+=1
 torch.save({'model':cpu.state_dict(),'source':'official training games only; train/val games disjoint','learning_rate':1e-5,'updates':steps,'parameter_drift':drift,'baseline':baseline,'source_validation':updated},OUT/'candidate.pt')
 cpu.eval();wrapper=Export(cpu).eval();sample=torch.randn(1,3,126,224)
 torch.onnx.export(wrapper,sample,str(OUT/'clf.onnx'),input_names=['input'],output_names=['probabilities'],opset_version=17)
 import onnxruntime as ort
 opts=ort.SessionOptions();opts.intra_op_num_threads=4
 session=ort.InferenceSession(str(OUT/'clf.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
 with torch.inference_mode():expected=wrapper(sample).numpy()
 actual=session.run(None,{'input':sample.numpy()})[0];assert np.allclose(expected,actual,atol=1e-5,rtol=1e-4)
 result={'source':'8400 official training frames; 1800 validation frames from six disjoint games; public unused','architecture_unchanged':True,'learning_rate':1e-5,'updates':steps,'selected_parameters':list(selected),'selected_parameter_count':sum(original[k].numel() for k in selected),'total_parameter_count':sum(p.numel() for p in cpu.parameters()),'max_relative_tensor_drift':max(drift.values()),'parameter_drift':drift,'frozen_state_tensors_unchanged':frozen,'batch_norm_statistics_unchanged':True,'baseline':baseline,'source_validation':updated,'baseline_probability_max_error':baseline_difference,'training_seconds':time.monotonic()-start,'onnx_equivalence_verified':True,'onnx_sha256':hashlib.sha256((OUT/'clf.onnx').read_bytes()).hexdigest(),'checkpoint_sha256':hashlib.sha256((OUT/'candidate.pt').read_bytes()).hexdigest(),'eligible_for_full_evaluation':updated['non_game_correct']>=baseline['non_game_correct'] and updated['game_correct']>=baseline['game_correct']}
 np.savez_compressed(OUT/'held_out_probabilities.npz',baseline=p0,updated=p1,labels=labels)
 (OUT/'training_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print('BOUNDED_SCENE_FINE_TUNING_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
