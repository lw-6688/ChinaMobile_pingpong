set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
import pathlib,json,collections,av,cv2,numpy as np
root=pathlib.Path('/participant/codex_bb/analysis');root.mkdir(exist_ok=True)
requests=json.loads((root/'panel_requests.json').read_text());byvideo=collections.defaultdict(list)
for r in requests:byvideo[(r['task'],r['video_id'])].append(r)
panels=[]
for (task,vid),items in byvideo.items():
    inp=pathlib.Path('/participant')/task/'public_data'
    meta=next(v for v in json.loads((inp/'manifest.json').read_text())['videos'] if v['video_id']==vid)
    requested={r['frame_id']:r for r in items}
    with av.open(str(inp/meta['path'])) as container:
        for fid,frame in enumerate(container.decode(video=0)):
            if fid>max(requested):break
            if fid not in requested:continue
            r=requested[fid];rgb=frame.to_ndarray(format='rgb24');bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if task=='pingpang':
                x,y=int(r['x']),int(r['y']);cv2.circle(bgr,(x,y),20,(0,0,255),3)
                label=r['kind']+' '+vid+' frame='+str(fid)
            else:
                for g in r['gt']:
                    x1,y1,x2,y2=map(int,g['bbox']);cv2.rectangle(bgr,(x1,y1),(x2,y2),(0,255,0),2)
                    cv2.putText(bgr,'G'+str(g['track_id']),(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
                for p in r['pred']:
                    x1,y1,x2,y2=map(int,p['bbox']);cv2.rectangle(bgr,(x1,y1),(x2,y2),(0,0,255),2)
                    cv2.putText(bgr,'P'+str(p['track_id']),(x1,y2+15),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
                label='basketball frame='+str(fid)+' green=GT red=prediction'
            small=cv2.resize(bgr,(960,540));cv2.rectangle(small,(0,0),(960,32),(20,20,20),-1)
            cv2.putText(small,label,(12,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.imwrite(str(root/(r['case_id']+'.jpg')),small,[cv2.IMWRITE_JPEG_QUALITY,92])
            panels.append((r['case_id'],small))
for task in ['pp','bb']:
    group=[p for name,p in sorted(panels) if name.startswith(task)]
    for offset in range(0,len(group),4):
        subset=group[offset:offset+4]
        if len(subset)%2:subset.append(np.zeros_like(subset[0]))
        canvas=np.concatenate([np.concatenate(subset[i:i+2],axis=1) for i in range(0,len(subset),2)],axis=0)
        path=root/(task+'_panel_'+str(offset//4)+'.jpg');cv2.imwrite(str(path),canvas,[cv2.IMWRITE_JPEG_QUALITY,92])
        print('ERROR_PANEL',str(path),flush=True)
print('CPU_DECODE_ONLY_NO_GPU_TASKS')
PY
