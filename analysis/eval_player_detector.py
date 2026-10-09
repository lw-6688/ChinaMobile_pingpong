"""Evaluate detector AP on held-out official training games, independently of tracking."""
from pathlib import Path
import argparse,json,time
import cv2,numpy as np,torch
from core.trt import load_or_build
from codex_bb.gate_buffered.runtime import BufferedTrtInfer
from codex_bb.gate_buffered.player_detector import PlayerDetector

def iou(a,b):
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    a=np.asarray(a);b=np.asarray(b)
    p=np.maximum(a[:,None,:2],b[None,:,:2]);q=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(q-p,0).prod(2);aa=(a[:,2:]-a[:,:2]).prod(1);bb=(b[:,2:]-b[:,:2]).prod(1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-9)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--data',type=Path,default=Path('/participant/codex_bb/detector_data'));a=ap.parse_args()
    assert torch.cuda.is_available();torch.set_num_threads(4);cv2.setNumThreads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    import onnx
    m=onnx.load(str(a.model));inp=m.graph.input[0];shape=tuple(d.dim_value for d in inp.type.tensor_type.shape.dim)
    assert shape==(1,3,960,960),shape
    engine,how=load_or_build(a.model,a.out/'trt_cache',input_name=inp.name,shape=shape,log=print)
    infer=BufferedTrtInfer(engine);det=PlayerDetector(infer,input_size=(960,960),classes=[0],layout='e2e',conf_th=.001,top_k=100)
    rows=[json.loads(x) for x in (a.data/'samples.jsonl').read_text(encoding='utf-8').splitlines() if json.loads(x)['split']=='val']
    thresholds=np.arange(.5,1,.05);scores=[];matched=[];gt_count=0;oper_tp=oper_fp=oper_fn=0;start=time.monotonic()
    operating_candidates={str(t):{'tp':0,'fp':0} for t in [.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6]}
    for row in rows:
        im=cv2.imread(str(a.data/row['file']));assert im is not None
        pred=det.detect(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));pred=pred[np.argsort(-pred[:,4])] if len(pred) else pred
        gt=np.array([x['bbox'] for x in row['players']],dtype=np.float32).reshape(-1,4);gt_count+=len(gt)
        overlap=iou(pred[:,:4],gt);hits=np.zeros((len(pred),len(thresholds)),dtype=bool)
        for k,threshold in enumerate(thresholds):
            used=set()
            for j in range(len(pred)):
                order=np.argsort(-overlap[j])
                g=next((int(g) for g in order if overlap[j,g]>=threshold and int(g) not in used),None)
                if g is not None:used.add(g);hits[j,k]=True
        scores.extend(pred[:,4].tolist());matched.extend(hits.tolist())
        for value,count in operating_candidates.items():
            limit=min(12,int(np.sum(pred[:,4]>=float(value))))
            tp=int(hits[:limit,0].sum());count['tp']+=tp;count['fp']+=limit-tp
        operating=pred[pred[:,4]>=.35][:12];ov=iou(operating[:,:4],gt);used=set();tp=0
        for j in range(len(operating)):
            order=np.argsort(-ov[j]);g=next((int(g) for g in order if ov[j,g]>=.5 and int(g) not in used),None)
            if g is not None:used.add(g);tp+=1
        oper_tp+=tp;oper_fp+=len(operating)-tp;oper_fn+=len(gt)-tp
    order=np.argsort(-np.array(scores));hits=np.array(matched,dtype=bool).reshape(-1,len(thresholds))[order];aps=[]
    for k in range(len(thresholds)):
        tp=np.cumsum(hits[:,k]);fp=np.cumsum(~hits[:,k]);recall=tp/max(gt_count,1);precision=tp/np.maximum(tp+fp,1)
        envelope=np.maximum.accumulate(precision[::-1])[::-1]
        aps.append(float(np.mean([envelope[np.flatnonzero(recall>=r)[0]] if np.any(recall>=r) else 0 for r in np.linspace(0,1,101)])))
    for count in operating_candidates.values():
        count['fn']=gt_count-count['tp'];count['precision']=count['tp']/max(count['tp']+count['fp'],1)
        count['recall']=count['tp']/max(gt_count,1);count['f1']=2*count['tp']/max(2*count['tp']+count['fp']+count['fn'],1)
    eligible=[(float(t),v) for t,v in operating_candidates.items() if float(t)>=.1 and v['precision']>=.95]
    best_point=max(eligible,key=lambda p:p[1]['f1']) if eligible else (.35,operating_candidates['0.35'])
    info={'model':str(a.model),'validation_source':'6 held-out official training games; public unused',
          'frames':len(rows),'gt_boxes':gt_count,'ap50':aps[0],'ap50_95':float(np.mean(aps)),
          'ap_iou_thresholds':thresholds.tolist(),'ap_by_iou':aps,
          'operating_point':{'confidence':.35,'top_k':12,'tp':oper_tp,'fp':oper_fp,'fn':oper_fn,
                             'precision':oper_tp/max(oper_tp+oper_fp,1),'recall':oper_tp/max(gt_count,1)},
          'operating_candidates':operating_candidates,'calibrated_confidence':best_point[0],
          'calibration_policy':'max held-out F1 subject to precision>=95%, confidence>=0.1; no public tuning',
          'seconds':time.monotonic()-start,'trt_backend':how,'note':'Single-class 101-point interpolated AP; not competition tracking score'}
    (a.out/'metrics.json').write_text(json.dumps(info,indent=2));print('HELD_OUT_DETECTOR_RESULT',json.dumps(info),flush=True)

if __name__=='__main__':main()
