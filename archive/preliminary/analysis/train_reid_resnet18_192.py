"""Video-local player ReID pilot, with held-out games and resumable checkpoints."""
from pathlib import Path
from collections import defaultdict
import argparse,json,random,time,os
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,Sampler
from torchvision.models import resnet18,ResNet18_Weights

MEAN=np.array([.485,.456,.406],np.float32);STD=np.array([.229,.224,.225],np.float32)
class Crops(Dataset):
    def __init__(self,rows,root,identities,augment=False):
        self.rows=rows;self.root=root;self.ids=identities;self.augment=augment
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];img=cv2.imread(str(self.root/r['file']))
        if img is None:raise RuntimeError('Missing identity crop')
        assert img.shape[:2]==(192,96),'High-resolution original-video crop required'
        img=img[:,:,::-1].astype(np.float32)/255
        if self.augment:
            if random.random()<.3:img=img[:,::-1]
            img=np.clip(img*random.uniform(.9,1.1),0,1)
        x=np.ascontiguousarray(((img-MEAN)/STD).transpose(2,0,1))
        return torch.from_numpy(x),self.ids[(r['video_id'],r['track_id'])]

class PlayerModel(nn.Module):
    def __init__(self,nclasses,pretrained):
        super().__init__();m=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features=nn.Sequential(*list(m.children())[:-2]);self.pool=nn.AdaptiveAvgPool2d(1);self.neck=nn.BatchNorm1d(512)
        self.classifier=nn.Linear(512,nclasses,bias=False)
    def encode(self,x):return nn.functional.normalize(self.neck(self.pool(self.features(x)).flatten(1)),dim=1)
    def forward(self,x):
        e=self.encode(x);return e,self.classifier(e)*16

class Batches(Sampler):
    def __init__(self,rows,steps):
        self.steps=steps;group=defaultdict(lambda:defaultdict(list))
        for i,r in enumerate(rows):group[r['video_id']][r['track_id']].append(i)
        self.group={v:{k:x for k,x in ids.items() if len(x)>=2} for v,ids in group.items()}
        self.group={v:ids for v,ids in self.group.items() if len(ids)>=2}
        assert self.group,'Insufficient identities'
    def __len__(self):return self.steps
    def __iter__(self):
        vids=list(self.group)
        for _ in range(self.steps):
            g=self.group[random.choice(vids)];ids=random.sample(list(g),min(8,len(g)))
            yield [i for k in ids for i in random.choices(g[k],k=4)]

def atomic_save(data,path):
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);os.replace(tmp,path)

def validate(model,loader,rows,device):
    model.eval();emb=[]
    with torch.inference_mode():
        for x,_ in loader:emb.append(model.encode(x.to(device,non_blocking=True)).cpu().numpy())
    e=np.concatenate(emb);videos=defaultdict(list)
    for i,r in enumerate(rows):videos[r['video_id']].append(i)
    correct=total=0;positives=[];negatives=[];rng=np.random.default_rng(42)
    for inds in videos.values():
        arr=np.array(inds);sim=e[arr]@e[arr].T
        times=np.array([rows[i]['frame_id'] for i in inds]);ids=np.array([rows[i]['track_id'] for i in inds])
        allowed=np.abs(times[:,None]-times[None,:])>=25
        same=ids[:,None]==ids[None,:]
        for i in range(len(inds)):
            pos=np.flatnonzero(allowed[i]&same[i]);neg=np.flatnonzero(allowed[i]&~same[i])
            if not len(pos) or not len(neg):continue
            winner=int(np.argmax(np.where(allowed[i],sim[i],-2)))
            total+=1;correct+=bool(ids[winner]==ids[i])
            positives.extend(sim[i,rng.choice(pos,min(8,len(pos)),replace=False)].tolist())
            negatives.extend(sim[i,rng.choice(neg,min(16,len(neg)),replace=False)].tolist())
    assert total and negatives and positives
    threshold=float(np.quantile(negatives,.99))
    return {'temporal_gap_frames':25,'queries':total,'rank1':correct/total,
            'cosine_threshold_at_1pct_false_match':threshold,
            'positive_accept_at_1pct_false_match':float(np.mean(np.array(positives)>=threshold)),
            'negative_pairs':len(negatives),'positive_pairs':len(positives)}

class Export(nn.Module):
    def __init__(self,m):super().__init__();self.model=m
    def forward(self,x):return self.model.encode(x)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('/participant/codex_bb/train_reid_resnet18_192'))
    ap.add_argument('--data',type=Path,default=Path('/participant/codex_bb/reid_crops_highres'))
    ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--steps',type=int,default=400)
    ap.add_argument('--max-minutes',type=float,default=15);a=ap.parse_args();a.root.mkdir(exist_ok=True)
    cv2.setNumThreads(1);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026)
    assert torch.cuda.is_available(),'No GPU; training not started'
    rows=[json.loads(x) for x in (a.data/'samples.jsonl').read_text().splitlines()]
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    assert not {r['game'] for r in train}&{r['game'] for r in val}
    keys=sorted({(r['video_id'],r['track_id']) for r in rows});mapping={k:i for i,k in enumerate(keys)}
    # Each training batch contains a single video; local GT identities are never assumed equal across clips.
    # Only identities from that video participate in its classification and triplet negatives.
    train_map={k:i for i,k in enumerate(sorted({(r['video_id'],r['track_id']) for r in train}))}
    tr=DataLoader(Crops(train,a.data,train_map,True),batch_sampler=Batches(train,a.steps),num_workers=4,pin_memory=True,persistent_workers=True)
    va=DataLoader(Crops(val,a.data,mapping),batch_size=128,num_workers=4,pin_memory=True,persistent_workers=True)
    last=a.root/'last.pt';model=PlayerModel(len(train_map),not last.exists());device=torch.device('cuda');model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler()
    start=0;best_key=(-1.,-1.)
    if last.exists():
        c=torch.load(last,map_location='cpu');model.load_state_dict(c['model']);optimizer.load_state_dict(c['optimizer']);scaler.load_state_dict(c['scaler'])
        start=c['epoch']+1;best_key=tuple(c['best_key']);random.setstate(c['python_rng']);np.random.set_state(c['numpy_rng']);torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state_all(c['cuda_rng'])
    info={'source':'official training videos only','pretrained':'TorchVision ResNet18 ImageNet1K_V1',
          'train_images':len(train),'val_images':len(val),'training_identities':len(train_map),'public_used_for_training':False,
          'negative_scope':'same video only; train/val games disjoint','input':[3,192,96],'embedding_dimensions':512}
    (a.root/'data_info.json').write_text(json.dumps(info,indent=2));print('REID_DATA',json.dumps(info),flush=True)
    if start==0:
        baseline=validate(model,va,val,device);(a.root/'baseline.json').write_text(json.dumps(baseline,indent=2))
        print('PRETRAINED_BASELINE',json.dumps(baseline),flush=True)
        best_key=(baseline['rank1'],baseline['positive_accept_at_1pct_false_match'])
        atomic_save({'model':model.state_dict(),'epoch':-1,'metrics':baseline,'info':info},a.root/'best.pt')
    class_sets=defaultdict(list)
    for (vid,_),idx in train_map.items():class_sets[vid].append(idx)
    masks={vid:torch.tensor(ids,device=device) for vid,ids in class_sets.items()}
    class_vid={idx:vid for (vid,_),idx in train_map.items()}
    deadline=time.monotonic()+a.max_minutes*60
    for epoch in range(start,a.epochs):
        t=time.monotonic();model.train();loss_sum=0
        for x,y in tr:
            vid=class_vid[int(y[0])];classes=masks[vid];x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                e,logits=model(x);targets=(y[:,None]==classes[None,:]).to(torch.int64).argmax(1)
                ce=nn.functional.cross_entropy(logits[:,classes],targets,label_smoothing=.05)
                distance=1-e.float()@e.float().T;same=y[:,None]==y[None,:]
                same.fill_diagonal_(False)
                hp=distance.masked_fill(~same,-1).max(1).values;hn=distance.masked_fill(same|torch.eye(len(y),device=device,dtype=torch.bool),2).min(1).values
                triplet=torch.relu(hp-hn+.2).mean();loss=ce+triplet
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();loss_sum+=loss.item()
        result=validate(model,va,val,device);key=(result['rank1'],result['positive_accept_at_1pct_false_match']);better=key>best_key
        if better:best_key=key
        record={'epoch':epoch+1,'loss':loss_sum/len(tr),'seconds':time.monotonic()-t,'validation':result,'best':better}
        with (a.root/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        c={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,
           'best_key':best_key,'metrics':result,'info':info,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
           'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
        atomic_save(c,last)
        if better:atomic_save(c,a.root/'best.pt')
        if epoch in [2,5,11]:atomic_save(c,a.root/f'epoch{epoch+1}.pt')
        print('REID_EPOCH',json.dumps(record),flush=True)
        if time.monotonic()>deadline:break
    best=torch.load(a.root/'best.pt',map_location='cpu');model.cpu().eval();model.load_state_dict(best['model'])
    exported=Export(model).eval();x=torch.randn(16,3,192,96)
    onnx_path=a.root/'reid_resnet18.onnx'
    torch.onnx.export(exported,x,str(onnx_path),input_names=['images'],output_names=['features'],opset_version=13,
                      dynamic_axes={'images':{0:'batch'},'features':{0:'batch'}})
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(onnx_path),sess_options=opts,providers=['CPUExecutionProvider'])
    with torch.inference_mode():expected=exported(x).numpy()
    actual=sess.run(None,{'images':x.numpy()})[0];assert np.allclose(expected,actual,atol=3e-5,rtol=1e-4)
    summary={'best_epoch':best['epoch']+1,'best_metrics':best['metrics'],'onnx_torch_verified':True,'info':info}
    (a.root/'summary.json').write_text(json.dumps(summary,indent=2));print('REID_EXPORT_VERIFIED',json.dumps(summary),flush=True)

if __name__=='__main__':main()
