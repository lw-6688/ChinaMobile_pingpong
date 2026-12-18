"""Small stand-alone review book; original video stays local."""
import base64,json,cv2
from pathlib import Path

def build(src,dest,limit=40):
    rows=[json.loads(x) for x in (dest/'predictions.jsonl').read_text().splitlines() if x.strip()]
    clips=[]
    videos=json.loads((src/'manifest.json').read_text())['videos']
    for v in videos:
        events=[e for e in rows if e['video_id']==v['video_id']][:limit-len(clips)]
        if not events:continue
        cap=cv2.VideoCapture(str(src/v['path']))
        try:
            index=0
            frames={}
            for event in sorted(events,key=lambda e:e['frame_id']):
                f=event['frame_id']
                start=max(0,f-5)
                end=min(v['n_frames'],f+6)
                frames={i:j for i,j in frames.items() if i>=start}
                while index<end:
                    ok,im=cap.read()
                    if not ok:raise IOError(f"Cannot read {v['path']} frame {index}")
                    if index>=start:
                        h,w=im.shape[:2]
                        small=cv2.resize(im,(800,round(h*800/w)),interpolation=cv2.INTER_AREA)
                        frames[index]=base64.b64encode(cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,84])[1]).decode()
                    index+=1
                clips.append(dict(**event,start=start,frames=[frames[k] for k in range(start,end)],
                                  w=v['width'],h=v['height'],fps=v['fps'],angle=v['angle']))
        finally:cap.release()
    page=Path(__file__).with_name('review_template.html').read_text()
    payload=json.dumps(dict(clips=clips,count=len(rows),videos=len(videos)),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    (dest/'review.html').write_text(page.replace('/*PAYLOAD*/',payload),encoding='utf-8')
