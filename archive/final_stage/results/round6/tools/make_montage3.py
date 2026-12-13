import json
from pathlib import Path
import cv2, numpy as np
ROOT=Path("/root/pingpong-finals"); PUB=ROOT/"work-single/pingpang/public_data"; DIAG=ROOT/"diag"; OUT=ROOT/"montage3"; OUT.mkdir(exist_ok=True)
manifest=json.loads((PUB/"manifest.json").read_text(encoding="utf-8")); by_id={v["video_id"]:v for v in manifest["videos"]}
gt=[json.loads(l) for l in (PUB/"gt_public.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
preds=[json.loads(l) for l in (ROOT/"runs/r5-v5-1/predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
windows={
 "v000028_fn35":("v000028",29,41,(894,601)),
 "v000028_fp66":("v000028",59,71,(1024,589)),
 "v000038_fp53":("v000038",47,59,(881,545)),
 "v000085_fp21":("v000085",15,27,(1046,611)),
 "v000094_fn79":("v000094",73,85,(788,442)),
 "v000106_fn158":("v000106",152,164,(1156,451)),
}
CW,CH=320,180; SC=480/CW; COLS=4
def load(path,lo,hi):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG); out={}; i=0
    while True:
        ok,bgr=cap.read()
        if not ok: break
        if lo<=i<=hi: out[i]=bgr
        i+=1
        if i>hi: break
    cap.release(); return out
def draw(frame,fid,anchor,traj,gt_pts,pred_pts):
    ax,ay=anchor
    x0=int(min(max(ax-CW/2,0),1920-CW)); y0=int(min(max(ay-CH/2,0),1080-CH))
    img=cv2.resize(frame[y0:y0+CH,x0:x0+CW],(480,270),interpolation=cv2.INTER_CUBIC)
    def m(x,y): return (int((x-x0)*SC),int((y-y0)*SC))
    for g in gt_pts: cv2.circle(img,m(g["x"],g["y"]),12,(0,220,0),2)
    for p in pred_pts: cv2.drawMarker(img,m(p["x"],p["y"]),(0,0,255),cv2.MARKER_CROSS,16,2)
    for f,x,y,c in traj:
        if abs(f-fid)<=1: cv2.circle(img,m(x,y),5,(0,255,255),-1)
    cv2.drawMarker(img,m(ax,ay),(255,0,255),cv2.MARKER_TILTED_CROSS,18,1)
    cv2.rectangle(img,(0,0),(480,24),(0,0,0),-1)
    cv2.putText(img,f"f={fid}",(6,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    return img
for name,(vid,lo,hi,anchor) in windows.items():
    v=by_id[vid]; frames=load(PUB/v["path"],lo,hi); doc=json.loads((DIAG/f"{vid}.json").read_text())
    traj=[(int(f),float(x),float(y),float(c)) for f,x,y,c in doc["trajectory"]]
    gt_pts=[g for g in gt if g["video_id"]==vid and lo<=int(g["frame_id"])<=hi]
    pred_pts=[p for p in preds if p["video_id"]==vid and lo<=int(p["frame_id"])<=hi]
    tiles=[draw(frames[f],f,anchor,traj,gt_pts,pred_pts) for f in sorted(frames)]
    rows=[]
    for i in range(0,len(tiles),COLS):
        row=tiles[i:i+COLS]
        while len(row)<COLS: row.append(np.zeros((270,480,3),np.uint8))
        rows.append(np.hstack(row))
    cv2.imwrite(str(OUT/f"{name}.png"),np.vstack(rows)); print(name,flush=True)
print("done",flush=True)
