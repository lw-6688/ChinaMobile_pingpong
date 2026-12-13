"""Prepare player identity crops on CPU from official training data only."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, hashlib, json, math, shutil, tempfile, zipfile
import cv2

ROOT = Path(__file__).resolve().parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games-per-split', type=int, default=2)
    ap.add_argument('--stride', type=int, default=15)
    ap.add_argument('--all-videos', action='store_true')
    a = ap.parse_args()
    assert a.stride > 0 and a.games_per_split > 0
    cv2.setNumThreads(2)
    split = json.loads((ROOT/'precision_plan/basketball_training_split.json').read_text(encoding='utf-8'))
    selected = []
    if a.all_videos:
        selected = split['videos']
    for group in ('train', 'val'):
        if a.all_videos: break
        games = set()
        for v in split['videos']:
            if v['split'] == group and v['game'] not in games:
                games.add(v['game']); selected.append(v)
                if len(games) >= a.games_per_split: break
    assert not {v['game'] for v in selected if v['split']=='train'} & {v['game'] for v in selected if v['split']=='val'}
    wanted = {v['video_id'] for v in selected}
    out = ROOT/'precision_plan/reid_crops'
    out.mkdir(exist_ok=True)
    annotations = defaultdict(lambda: defaultdict(list))
    records = []; excluded = Counter()
    with zipfile.ZipFile(ROOT.parent/'bb_train_data.zip') as z:
        with z.open('bb_train_data/gt_train.jsonl') as f:
            for line in f:
                row = json.loads(line)
                if row['video_id'] in wanted and row['frame_id'] % a.stride == 0:
                    annotations[row['video_id']][row['frame_id']].append(row)
        for v in selected:
            key = hashlib.sha256(v['video_id'].encode()).hexdigest()[:16]
            folder = out/v['split']/key
            folder.mkdir(parents=True, exist_ok=True)
            # Controlled temporary path avoids archive path traversal and removes only its own file.
            with tempfile.TemporaryDirectory(prefix='codex-reid-') as tmp:
                path = Path(tmp)/'video.mp4'
                with z.open('bb_train_data/'+v['path']) as src, path.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                cap = cv2.VideoCapture(str(path))
                if not cap.isOpened(): raise RuntimeError('Unable to decode '+v['video_id'])
                fid = 0
                try:
                    while cap.grab():
                        if fid in annotations[v['video_id']]:
                            ok, frame = cap.retrieve()
                            if not ok: raise RuntimeError('Frame decode failed')
                            h, w = frame.shape[:2]
                            for row in annotations[v['video_id']][fid]:
                                x1,y1,x2,y2 = row['bbox']
                                if x2-x1 < 16 or y2-y1 < 32:
                                    excluded['small_boxes'] += 1; continue
                                dx,dy = (x2-x1)*.05,(y2-y1)*.05
                                left,top = max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy))
                                right,bottom = min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))
                                if right<=left or bottom<=top:
                                    excluded['empty_clipped_boxes'] += 1; continue
                                name = f"{int(row['track_id']):04d}_{fid:06d}.jpg"
                                crop = cv2.resize(frame[top:bottom,left:right], (64,128), interpolation=cv2.INTER_AREA)
                                target = folder/name
                                encoded_ok, encoded = cv2.imencode('.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,90])
                                if not encoded_ok:
                                    raise RuntimeError('Could not save crop')
                                target.write_bytes(encoded.tobytes())
                                records.append({'file':target.relative_to(out).as_posix(),'split':v['split'],
                                                'game':v['game'],'video_id':v['video_id'],'frame_id':fid,
                                                'track_id':row['track_id'],'identity_key':[v['video_id'],row['track_id']],
                                                'bbox':row['bbox'],'source_width':w,'source_height':h})
                        fid += 1
                finally: cap.release()
                assert fid == v['n_frames'], (v['video_id'],fid,v['n_frames'])
            print('CROPS_PREPARED',v['split'],key,sum(r['video_id']==v['video_id'] for r in records),flush=True)
    (out/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    info = {'source':'official bb_train_data.zip only','stride':a.stride,'crop_width':64,'crop_height':128,
            'videos':selected,'counts':dict(Counter(r['split'] for r in records)),
            'identities':{g:len({tuple(r['identity_key']) for r in records if r['split']==g}) for g in ('train','val')},
            'excluded':dict(excluded),'public_used_for_training':False,'gpu_used':False}
    (out/'data_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print('CPU_DATA_READY',json.dumps({k:info[k] for k in ('counts','identities','excluded','gpu_used')}),flush=True)

if __name__ == '__main__': main()
