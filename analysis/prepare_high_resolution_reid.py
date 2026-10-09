"""Re-crop official training frames at 96x192; preserve the existing game split."""
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,hashlib,json,math,shutil,tempfile,time,zipfile
import cv2

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--samples',type=Path,required=True)
 ap.add_argument('--split',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);scratch=out/'scratch';scratch.mkdir(exist_ok=True)
 cv2.setNumThreads(1);start=time.monotonic()
 rows=[json.loads(x) for x in args.samples.read_text(encoding='utf-8').splitlines()]
 assert not {r['game'] for r in rows if r['split']=='train'}&{r['game'] for r in rows if r['split']=='val'}
 videos={v['video_id']:v for v in json.loads(args.split.read_text(encoding='utf-8'))['videos']}
 selected=defaultdict(lambda:defaultdict(list))
 for r in rows:selected[r['video_id']][r['frame_id']].append(r)
 def prepare(vid,frames):
  video=videos[vid];assert all(r['split']==video['split'] for batch in frames.values() for r in batch)
  count=0
  with tempfile.TemporaryDirectory(prefix='official-video-',dir=scratch) as temporary:
   tmp=Path(temporary).resolve();assert tmp.parent==scratch.resolve()
   path=tmp/'video.mp4'
   with zipfile.ZipFile(args.archive) as z,z.open('bb_train_data/'+video['path']) as source,path.open('wb') as target:shutil.copyfileobj(source,target)
   cap=cv2.VideoCapture(str(path));assert cap.isOpened();fid=0
   try:
    while cap.grab():
     if fid in frames:
      ok,image=cap.retrieve();assert ok;h,w=image.shape[:2]
      for row in frames[fid]:
       name=out/row['file'];name.parent.mkdir(parents=True,exist_ok=True)
       if name.exists():count+=1;continue
       x1,y1,x2,y2=row['bbox'];dx=(x2-x1)*.05;dy=(y2-y1)*.05
       left,top=max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy))
       right,bottom=min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy));assert right>left and bottom>top
       crop=cv2.resize(image[top:bottom,left:right],(96,192),interpolation=cv2.INTER_AREA)
       ok,encoded=cv2.imencode('.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,95]);assert ok
       name.write_bytes(encoded.tobytes());count+=1
     fid+=1
   finally:cap.release()
   assert fid==video['n_frames']
  return count
 total=0
 with ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(prepare,vid,frames) for vid,frames in selected.items()]
  for n,f in enumerate(as_completed(futures),1):
   total+=f.result();print('HIGH_RESOLUTION_SOURCE_VIDEO',n,'of',len(futures),'crops',total,flush=True)
 assert total==len(rows)
 (out/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 record={'source':'official bb_train_data.zip only; re-cropped from original videos',
  'public_used_for_training':False,'counts':dict(Counter(r['split'] for r in rows)),
  'input':[3,192,96],'same_samples_sha256':hashlib.sha256(args.samples.read_bytes()).hexdigest(),
  'game_split_preserved':True,'videos':len(selected),'seconds':time.monotonic()-start}
 (out/'data_info.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
 print('HIGH_RESOLUTION_OFFICIAL_CROPS_READY',json.dumps(record),flush=True)
if __name__=='__main__':main()
