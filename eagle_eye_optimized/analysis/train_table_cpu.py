"""Train a spatial table-box head on frozen ImageNet features, entirely on CPU."""
from pathlib import Path
import json,time,random,os
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
ROOT=Path('/participant/codex_pp/train_table_v1');DATA=Path('/participant/codex_pp/table_data')
MEAN=np.array([.485,.456,.406],np.float32);STD=np.array([.229,.224,.225],np.float32)

class Frames(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];im=cv2.imread(str(DATA/row['file']));assert im is not None
        rgb=im[:,:,::-1].astype(np.float32)/255
        return torch.from_numpy(np.ascontiguousarray(((rgb-MEAN)/STD).transpose(2,0,1))),torch.tensor(row['box'])

class TableModel(nn.Module):
    def __init__(self):
        super().__init__();self.features=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features
        self.pool=nn.AdaptiveAvgPool2d((3,5));self.head=nn.Sequential(nn.Linear(8640,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,4))
        self.register_buffer('feature_mean',torch.zeros(1,8640));self.register_buffer('feature_std',torch.ones(1,8640))
        for p in self.features.parameters():p.requires_grad_(False)
    def encode(self,x):return self.pool(self.features(x)).flatten(1)
    def boxes(self,features):
        features=((features-self.feature_mean)/self.feature_std).clamp(-8,8)
        z=self.head(features).sigmoid();left,top=z[:,0],z[:,1]
        right=left+(1-left)*z[:,2];bottom=top+(1-top)*z[:,3]
        return torch.stack([left,top,right,bottom],1)
    def forward(self,x):return self.boxes(self.encode(x))

def metric(pred,gt):
    inter=(torch.minimum(pred[:,2:],gt[:,2:])-torch.maximum(pred[:,:2],gt[:,:2])).clamp(min=0).prod(1)
    union=(pred[:,2:]-pred[:,:2]).prod(1)+(gt[:,2:]-gt[:,:2]).prod(1)-inter
    iou=inter/union.clamp(min=1e-8)
    errors=torch.stack([pred[:,0]-gt[:,0],pred[:,1]-gt[:,1],gt[:,2]-pred[:,2],gt[:,3]-pred[:,3]],1).clamp(min=0).max(1).values
    return {'mean_iou':float(iou.mean()),'median_iou':float(iou.median()),'edge_error_99pct':float(torch.quantile(errors,.99))}

def save(data,path):
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);os.replace(tmp,path)

def main():
    ROOT.mkdir(exist_ok=True);torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);start=time.monotonic()
    rows=[json.loads(x) for x in (DATA/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
    assert not {r['source_group'] for r in tr}&{r['source_group'] for r in va}
    model=TableModel().eval();embeddings=[];labels=[]
    for subset in [tr,va]:
        values=[];ys=[]
        with torch.inference_mode():
            for x,y in DataLoader(Frames(subset),batch_size=48,num_workers=2):values.append(model.encode(x));ys.append(y)
        embeddings.append(torch.cat(values));labels.append(torch.cat(ys))
    model.feature_mean.copy_(embeddings[0].mean(0,keepdim=True));model.feature_std.copy_(embeddings[0].std(0,keepdim=True).clamp(min=.1))
    print('TABLE_CPU_FEATURES_READY',len(tr),len(va),'seconds',round(time.monotonic()-start,1),flush=True)
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=1e-3,weight_decay=.001);best=-1
    for epoch in range(20):
        model.head.train();order=torch.randperm(len(tr));total=0
        for chunk in order.split(96):
            pred=model.boxes(embeddings[0][chunk]);loss=nn.functional.smooth_l1_loss(pred,labels[0][chunk],beta=.05)
            optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss)
        model.eval()
        with torch.inference_mode():result=metric(model.boxes(embeddings[1]),labels[1])
        record={'epoch':epoch+1,'loss':total/len(order.split(96)),'validation':result}
        with (ROOT/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        checkpoint={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'validation':result}
        save(checkpoint,ROOT/'last.pt')
        if result['mean_iou']>best:best=result['mean_iou'];save(checkpoint,ROOT/'best.pt')
    best=torch.load(ROOT/'best.pt',map_location='cpu');model.load_state_dict(best['model']);model.eval();x=torch.randn(1,3,180,320)
    torch.onnx.export(model,x,str(ROOT/'table_v1.onnx'),input_names=['images'],output_names=['box'],opset_version=13)
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    sess=ort.InferenceSession(str(ROOT/'table_v1.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    with torch.inference_mode():expected=model(x).numpy()
    assert np.allclose(expected,sess.run(None,{'images':x.numpy()})[0],atol=3e-5,rtol=1e-4)
    info={'source':'official pingpong training table boxes; ImageNet initialization','train_frames':len(tr),'val_frames':len(va),
          'source_groups_disjoint':True,'public_used_for_training':False,'gpu_used':False,'best_epoch':best['epoch']+1,
          'validation':best['validation'],'onnx_torch_verified':True,'elapsed_seconds':time.monotonic()-start}
    (ROOT/'summary.json').write_text(json.dumps(info,indent=2));print('TABLE_CPU_TRAINING_COMPLETE',json.dumps(info),flush=True)

if __name__=='__main__':main()
