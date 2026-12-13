"""Make reproducible player-only detection data from official training videos."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,json,zipfile,tempfile,shutil,hashlib
import cv2
ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stride',type=int,default=25);a=ap.parse_args()
    assert a.stride>0
    cv2.setNumThreads(2)
    plan=json.loads((ROOT/'precision_plan/basketball_training_split.json').read_text(encoding='utf-8'))
    out=ROOT/'precision_plan/detector_data';out.mkdir(exist_ok=True)
    boxes=defaultdict(lambda:defaultdict(list));rows=[]
    with zipfile.ZipFile(ROOT.parent/'bb_train_data.zip') as z:
        with z.open('bb_train_data/gt_train.jsonl') as f:
            for line in f:
                r=json.loads(line)
                if r['frame_id']%a.stride==0:boxes[r['video_id']][r['frame_id']].append(r)
        for v in plan['videos']:
            key=hashlib.sha256(v['video_id'].encode()).hexdigest()[:16]
            images=out/'images'/v['split'];labels=out/'labels'/v['split']
            images.mkdir(parents=True,exist_ok=True);labels.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='codex-det-') as tmp:
                p=Path(tmp)/'video.mp4'
                with z.open('bb_train_data/'+v['path']) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst)
                cap=cv2.VideoCapture(str(p));assert cap.isOpened()
                fid=0
                try:
                    while cap.grab():
                        if fid%a.stride==0:
                            ok,frame=cap.retrieve();assert ok
                            h,w=frame.shape[:2];assert (w,h)==(v['width'],v['height'])
                            nw,nh=960,round(h*960/w)
                            frame=cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_LINEAR)
                            ok,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90]);assert ok
                            stem=f'{key}_{fid:06d}';(images/(stem+'.jpg')).write_bytes(buf.tobytes())
                            gt=[];txt=[]
                            for r in boxes[v['video_id']][fid]:
                                x1,y1,x2,y2=r['bbox']
                                x1,x2=max(0,x1),min(w,x2);y1,y2=max(0,y1),min(h,y2)
                                if x1>=x2 or y1>=y2:raise ValueError('Invalid official training box')
                                txt.append(f'0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
                                gt.append({'bbox':[x1*nw/w,y1*nh/h,x2*nw/w,y2*nh/h],'track_id':r['track_id']})
                            (labels/(stem+'.txt')).write_text('\n'.join(txt),encoding='utf-8')
                            rows.append({'file':f'images/{v["split"]}/{stem}.jpg','split':v['split'],'video_id':v['video_id'],
                                         'game':v['game'],'frame_id':fid,'width':nw,'height':nh,'players':gt})
                        fid+=1
                finally:cap.release()
                assert fid==v['n_frames']
            print('DETECTION_VIDEO_READY',v['split'],key,flush=True)
    assert not {r['game'] for r in rows if r['split']=='train'}&{r['game'] for r in rows if r['split']=='val'}
    (out/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (out/'dataset.yaml').write_text('path: /participant/codex_bb/detector_data\ntrain: images/train\nval: images/val\nnames:\n  0: player\n',encoding='utf-8')
    info={'source':'official bb_train_data.zip only','public_used_for_training':False,'stride':a.stride,
          'counts':dict(Counter(r['split'] for r in rows)),
          'boxes':{s:sum(len(r['players']) for r in rows if r['split']==s) for s in ('train','val')},
          'empty_frames':{s:sum(not r['players'] for r in rows if r['split']==s) for s in ('train','val')},
          'train_games':plan['train_games'],'val_games':plan['val_games'],'image_width':960,'gpu_used':False}
    (out/'data_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DETECTION_DATA_READY',json.dumps({k:info[k] for k in ('counts','boxes','empty_frames')}),flush=True)

if __name__=='__main__':main()
