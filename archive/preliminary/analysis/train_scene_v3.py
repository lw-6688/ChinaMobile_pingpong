"""Short, resumable scene-classifier pilot; splits come only from official training games."""
from pathlib import Path
import argparse,json,time,random,os
import cv2,numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights

MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)
class Frames(Dataset):
    def __init__(self,items,root,augment=False):self.items=items;self.root=root;self.augment=augment
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        it=self.items[i];img=cv2.imread(str(self.root/'frames'/it['file']))
        if img is None:raise RuntimeError('Missing training frame: '+it['file'])
        if img.shape[:2]!=(126,224):img=cv2.resize(img,(224,126))
        if self.augment and random.random()<.5:img=img[:,::-1]
        x=img[:,:,::-1].astype(np.float32)/255
        if self.augment:x=np.clip(x*random.uniform(.85,1.15),0,1)
        x=np.ascontiguousarray(((x-MEAN)/STD).transpose(2,0,1))
        return torch.from_numpy(x),int(it['label'])
def atomic_save(data,path):
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(data,temp);os.replace(temp,path)
def create_model(pretrained):
    model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
    return model
def metrics(model,loader,device):
    model.eval();conf=np.zeros((2,2),dtype=int);loss_sum=0;n=0
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            logits=model(x);loss_sum+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
            p=logits.argmax(1).cpu().numpy();labels=y.cpu().numpy()
            for a,b in zip(labels,p):conf[a,b]+=1
            n+=len(y)
    recall=conf.diagonal()/np.maximum(conf.sum(1),1)
    return {'confusion':conf.tolist(),'non_game_recall':float(recall[0]),'game_recall':float(recall[1]),
            'balanced_accuracy':float(recall.mean()),'loss':loss_sum/max(n,1)}
class Export(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return self.model(x).softmax(1)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('/participant/codex_bb/train_scene_v3'))
    ap.add_argument('--data',type=Path,default=Path('/participant/tools/bb/clf_data'))
    ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--max-minutes',type=float,default=15)
    a=ap.parse_args();a.root.mkdir(exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026)
    assert torch.cuda.is_available(),'CUDA unavailable: pilot did not start'
    split=json.loads((a.root/'training_split.json').read_text())
    video_split={v['video_id']:v['split'] for v in split['videos']}
    items=json.loads((a.data/'labels.json').read_text())
    assert all(it['video_id'] in video_split for it in items),'Frame labels do not match official manifest'
    train=[it for it in items if video_split[it['video_id']]=='train'];val=[it for it in items if video_split[it['video_id']]=='val']
    assert train and val
    counts=np.bincount([it['label'] for it in train],minlength=2);assert counts.min()>0
    info={'architecture':'mobilenet_v3_small','train_items':len(train),'val_items':len(val),
          'class_counts':counts.tolist(),'val_games':split['val_games'],'public_used_for_training':False}
    (a.root/'data_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    print('TRAINING_DATA',json.dumps(info,ensure_ascii=False),flush=True)
    loaders=[DataLoader(Frames(data,a.data,augment),batch_size=96,shuffle=augment,num_workers=4,
                        pin_memory=True,persistent_workers=True) for data,augment in [(train,True),(val,False)]]
    last=a.root/'last.pt';model=create_model(not last.exists());device=torch.device('cuda');model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler();start=0;best_key=(-1.,-1.,-1.)
    if last.exists():
        checkpoint=torch.load(last,map_location='cpu');model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer']);scaler.load_state_dict(checkpoint['scaler'])
        start=checkpoint['epoch']+1;best_key=tuple(checkpoint['best_key'])
        random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng']);torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        print('RESUMED_FROM_EPOCH',start,flush=True)
    weights=torch.tensor(len(train)/(2*counts),device=device,dtype=torch.float32)
    criterion=nn.CrossEntropyLoss(weight=weights)
    deadline=time.monotonic()+60*a.max_minutes
    history=[]
    for epoch in range(start,a.epochs):
        t=time.monotonic();model.train();total=0;n=0
        for x,y in loaders[0]:
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():loss=criterion(model(x),y)
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            total+=loss.item()*len(y);n+=len(y)
        result=metrics(model,loaders[1],device)
        key=(min(result['game_recall'],result['non_game_recall']),result['balanced_accuracy'],-result['loss'])
        better=key>best_key
        if better:best_key=key
        record={'epoch':epoch+1,'train_loss':total/max(n,1),'val':result,'seconds':time.monotonic()-t,'best':better}
        history.append(record)
        with (a.root/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        checkpoint={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                    'epoch':epoch,'best_key':best_key,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                    'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'info':info}
        atomic_save(checkpoint,last)
        if better:atomic_save(checkpoint,a.root/'best.pt')
        print('EPOCH',json.dumps(record),flush=True)
        if time.monotonic()>deadline:
            print('TIME_BUDGET_REACHED_AFTER_SAVED_EPOCH',flush=True);break
    model=create_model(False);checkpoint=torch.load(a.root/'best.pt',map_location='cpu');model.load_state_dict(checkpoint['model']);model.eval()
    wrapper=Export(model).eval();sample=torch.randn(1,3,126,224)
    torch.onnx.export(wrapper,sample,str(a.root/'scene_v3.onnx'),input_names=['input'],output_names=['probabilities'],opset_version=17)
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    sess=ort.InferenceSession(str(a.root/'scene_v3.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    with torch.inference_mode():expected=wrapper(sample).numpy()
    actual=sess.run(None,{'input':sample.numpy()})[0]
    assert np.allclose(expected,actual,atol=1e-5,rtol=1e-4),(expected,actual)
    print('PILOT_MODEL_EXPORTED_AND_ORT_EQUIVALENCE_VERIFIED',flush=True)
if __name__=='__main__':main()
