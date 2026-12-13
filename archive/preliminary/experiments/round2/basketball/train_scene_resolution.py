"""Higher resolution scene classifier; official games remain disjoint."""
from pathlib import Path
import json,time,random
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision.models import mobilenet_v3_small
ROOT=Path('/participant/codex_bb');DATA=ROOT/'detector_data';OUT=ROOT/'round2/scene_resolution';OUT.mkdir(parents=True,exist_ok=True)
H,W=216,384
class Frames(Dataset):
    def __init__(self,rows,augment):self.rows=rows;self.augment=augment
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];image=cv2.imread(str(DATA/row['file']));assert image is not None
        image=cv2.resize(image,(W,H))[:,:,::-1].astype(np.float32)/255
        if self.augment:
            image=np.clip(image*random.uniform(.85,1.15),0,1)
            if random.random()<.5:image=image[:,::-1]
        image=((image-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)
        return torch.from_numpy(np.ascontiguousarray(image)),int(bool(row['players']))
class Export(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return self.model(x).softmax(1)
def main():
    random.seed(2027);np.random.seed(2027);torch.manual_seed(2027);torch.set_num_threads(4);cv2.setNumThreads(1)
    assert torch.cuda.is_available()
    rows=[json.loads(x) for x in (DATA/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    assert not {r['game'] for r in train}&{r['game'] for r in val}
    model=mobilenet_v3_small(weights=None);model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
    model.load_state_dict(torch.load(ROOT/'train_scene_v3/best.pt',map_location='cpu')['model']);model.cuda()
    counts=np.bincount([int(bool(r['players'])) for r in train],minlength=2)
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(len(train)/(2*counts),device='cuda',dtype=torch.float32))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler()
    loaders=[DataLoader(Frames(r,a),batch_size=48,shuffle=a,num_workers=4,pin_memory=True,persistent_workers=True) for r,a in [(train,True),(val,False)]]
    best=(-1.,-1.);history=[];start=time.monotonic()
    for epoch in range(12):
        model.train();loss_sum=0;count=0
        for x,y in loaders[0]:
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():loss=criterion(model(x),y)
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();loss_sum+=loss.item()*len(y);count+=len(y)
        model.eval();prob=[];labels=[]
        with torch.inference_mode():
            for x,y in loaders[1]:prob.extend(model(x.cuda(non_blocking=True)).softmax(1)[:,0].cpu().tolist());labels.extend(y.tolist())
        prob=np.array(prob);labels=np.array(labels);threshold=float(np.quantile(prob[labels==1],.995));recall=float(np.mean(prob[labels==0]>threshold))
        bal=(float(np.mean(prob[labels==0]>.5))+float(np.mean(prob[labels==1]<=.5)))/2
        record={'epoch':epoch+1,'loss':loss_sum/count,'non_game_recall_at_game_995':recall,'threshold':threshold,'balanced_accuracy':bal,'seconds':time.monotonic()-start}
        history.append(record);key=(recall,bal)
        state={'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'record':record}
        torch.save(state,OUT/'last.pt')
        if key>best:best=key;torch.save(state,OUT/'best.pt')
        (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8');print('HIGHER_RESOLUTION_SCENE_EPOCH',json.dumps(record),flush=True)
    model.cpu();model.load_state_dict(torch.load(OUT/'best.pt',map_location='cpu')['model']);model.eval()
    torch.onnx.export(Export(model),torch.randn(1,3,H,W),str(OUT/'scene.onnx'),input_names=['input'],output_names=['probabilities'],opset_version=17)
    record={'source':'official training only; disjoint games','train_frames':len(train),'val_frames':len(val),'public_used_for_training':False,
            'input':[1,3,H,W],'best':torch.load(OUT/'best.pt',map_location='cpu')['record'],'training_seconds':time.monotonic()-start}
    (OUT/'summary.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print('HIGHER_RESOLUTION_SCENE_TRAINING_COMPLETE',json.dumps(record),flush=True)
if __name__=='__main__':main()
