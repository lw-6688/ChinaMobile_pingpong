"""Delayed video-level association based solely on visual measurements."""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from .tracker import IoUTracker,_iou,_center_cost

def scene_mask(probability,threshold=.5,mode='baseline'):
    probability=np.asarray(probability)
    if mode=='median':
        padded=np.pad(probability,(2,2),mode='edge')
        probability=np.median(np.stack([padded[j:j+len(probability)] for j in range(5)]),axis=0)
    mask=[];state=False;positive=negative=0
    for fid,p in enumerate(probability):
        if mode!='baseline' or fid%5==0:
            if p>threshold:positive+=1;negative=0
            else:negative+=1;positive=0
            if positive>=2:state=True
            elif negative>=2:state=False
        mask.append(state)
    return np.asarray(mask,dtype=bool)

class GeometryTracker(IoUTracker):
    def __init__(self,rescue=False,**kwargs):
        super().__init__(**kwargs);self.rescue=rescue
    def _associate(self,dets,det_idx,trk_idx,iou_th,allow_center=False):
        return super()._associate(dets,det_idx,trk_idx,iou_th,allow_center or self.rescue)

def robust_pool(selected):
    if len(selected)<2:return None
    matrix=np.stack([p[1] for p in selected])
    center=matrix.mean(0);center/=max(np.linalg.norm(center),1e-9)
    keep=max(2,int(np.ceil(.75*len(matrix))))
    subset=np.argsort(-(matrix@center),kind='stable')[:keep]
    result=matrix[subset].mean(0)
    return result/max(np.linalg.norm(result),1e-9)

def stitch(rows,features_by_id,threshold,margin=.03,max_gap=300,active_time=None,global_pool=False):
    grouped=defaultdict(list)
    for row in rows:grouped[row['track_id']].append(row)
    ids=sorted(grouped);n=len(ids)
    if n<2:return rows,[]
    first=[];last=[];head=[];tail=[]
    for tid in ids:
        events=grouped[tid];first.append(events[0]['frame_id']);last.append(events[-1]['frame_id'])
        points=features_by_id[tid]
        pooled=robust_pool
        clock=(lambda f:int(active_time[f])) if active_time is not None else (lambda f:f)
        head.append(pooled(points if global_pool else [p for p in points if clock(p[0])<=clock(first[-1])+50]))
        tail.append(pooled(points if global_pool else [p for p in points if clock(p[0])>=clock(last[-1])-50]))
    similarity=np.full((n,n),-2.,np.float32);cost=np.full((n,n),1e6,np.float64)
    for i,tid in enumerate(ids):
        if tail[i] is None:continue
        for j,next_id in enumerate(ids):
            raw_gap=first[j]-last[i]
            if raw_gap<=0:continue
            gap=int(active_time[first[j]]-active_time[last[i]]) if active_time is not None else raw_gap
            if gap<=0 or gap>max_gap or head[j] is None:continue
            a=np.array(grouped[tid][-1]['bbox'])[None];b=np.array(grouped[next_id][0]['bbox'])[None]
            distance=float(_center_cost(a,b)[0,0])
            if raw_gap<=15 and distance>1.5:continue
            sim=float(tail[i]@head[j]);similarity[i,j]=sim
            if sim>=threshold:cost[i,j]=1-sim+.05*gap/max_gap+.01*min(distance,3)
    # Ambiguous appearance is blocked in both retrieval directions.
    for i,j in zip(*np.where(cost<1e6)):
        alternatives=np.delete(similarity[i],j);reverse=np.delete(similarity[:,j],i)
        if similarity[i,j]-max(alternatives,default=-2)<margin or similarity[i,j]-max(reverse,default=-2)<margin:cost[i,j]=1e6
    a,b=linear_sum_assignment(cost);parents={tid:tid for tid in ids};links=[]
    def find(tid):
        while parents[tid]!=tid:parents[tid]=parents[parents[tid]];tid=parents[tid]
        return tid
    for i,j in zip(a,b):
        if cost[i,j]>=1e6:continue
        parents[find(ids[j])]=find(ids[i]);links.append({'from':ids[i],'to':ids[j],'similarity':float(similarity[i,j]),'gap':int(first[j]-last[i])})
    result=[{**row,'track_id':find(row['track_id'])} for row in rows]
    assert len({(r['frame_id'],r['track_id']) for r in result})==len(result),'Stitch produced duplicate frame identity'
    return result,links

def track_sequence(frames,dets,embeddings,probability,options):
    mask=scene_mask(probability,options.get('scene_threshold',.5),options.get('scene_mode','baseline'))
    from .online_appearance_tracker import OnlineAppearanceTracker
    tracker=OnlineAppearanceTracker(appearance_weight=options.get('online_weight',0),pair_threshold=options.get('pair_threshold',.5186741948127747),high_th=options.get('high_threshold',.1),low_th=.1,
        iou_th_high=options.get('iou_threshold',.4),rescue=options.get('rescue',False))
    features=defaultdict(list);rows=[];pause=0
    for fid in range(len(probability)):
        if mask[fid]:pause+=1;continue
        if options.get("reset_after_pause",False) and pause>=tracker.max_age:
            tracker.tracks=[];tracker.features={}
        pause=0
        inds=np.flatnonzero(frames==fid);boxes=dets[inds]
        tracks=tracker.update(boxes,embeddings[inds] if fid%2==0 else np.zeros_like(embeddings[inds]))
        for tid,box in tracks:
            row={'frame_id':fid,'track_id':tid,'bbox':[float(x) for x in box]};rows.append(row)
            if len(inds) and np.any(embeddings[inds]):
                overlap=_iou(np.array(box)[None],boxes[:,:4])[0];k=int(np.argmax(overlap))
                if overlap[k]>.99:features[tid].append((fid,embeddings[inds[k]]))
    links=[]
    if options.get('appearance_threshold') is not None:
        rows,links=stitch(rows,features,options['appearance_threshold'],active_time=np.cumsum(~mask) if options.get('active_time_stitch',False) else None,global_pool=options.get('global_pool',False))
    return rows,{'links':links,'non_game_frames':int(mask.sum()),'unique_tracks':len({r['track_id'] for r in rows})}
