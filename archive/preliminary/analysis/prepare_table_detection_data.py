"""Prepare higher-resolution YOLO table samples from the same official annotations."""
from pathlib import Path
from collections import defaultdict
import cv2,json
root=Path('/participant/codex_pp');source=Path('/root/pp_train_data');out=root/'table_detector_data';out.mkdir(exist_ok=True)
plan=json.loads((root/'pingpang_training_split.json').read_text(encoding='utf-8'))
rows=[json.loads(x) for x in (root/'table_data/samples.jsonl').read_text(encoding='utf-8').splitlines()]
by_video=defaultdict(dict)
for r in rows:by_video[r['video_id']][r['frame_id']]=r
cv2.setNumThreads(2)
for v in plan['videos']:
    frame_rows=by_video[v['video_id']]
    if not frame_rows:continue
    folder=out/'images'/v['split'];labels=out/'labels'/v['split'];folder.mkdir(parents=True,exist_ok=True);labels.mkdir(parents=True,exist_ok=True)
    video=source/v['video_path'];assert video.resolve().is_relative_to(source)
    cap=cv2.VideoCapture(str(video));assert cap.isOpened();fid=0
    try:
        while cap.grab():
            if fid in frame_rows:
                r=frame_rows[fid];ok,frame=cap.retrieve();assert ok
                frame=cv2.resize(frame,(640,360),interpolation=cv2.INTER_LINEAR)
                ok,jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90]);assert ok
                name=Path(r['file']).name;stem=Path(name).stem;(folder/name).write_bytes(jpeg.tobytes())
                x1,y1,x2,y2=r['box'];(labels/(stem+'.txt')).write_text(f'0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}',encoding='utf-8')
            fid+=1
    finally:cap.release()
    assert fid==v['n_frames']
(out/'dataset.yaml').write_text('path: /participant/codex_pp/table_detector_data\ntrain: images/train\nval: images/val\nnames:\n  0: table\n',encoding='utf-8')
(out/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
print('TABLE_DETECTION_DATA_READY',len(rows),'official training only; held-out source groups; CPU only',flush=True)
