"""Plan reproducible held-out source splits using only official training annotations."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'precision_plan';OUT.mkdir(exist_ok=True)
def rank(group):return hashlib.sha256(('codex-precision-v1:'+group).encode()).hexdigest()
with zipfile.ZipFile(ROOT.parent/'bb_train_data.zip') as z:
    manifest=json.loads(z.read('bb_train_data/manifest.json'))
    counts=Counter()
    with z.open('bb_train_data/gt_train.jsonl') as stream:
        for line in stream:
            g=json.loads(line);counts[(g['video_id'],int(g['frame_id']))]+=1
    games=sorted({v['game'] for v in manifest['videos']},key=rank)
    val=set(games[:6]);public=json.loads((ROOT/'snapshot_20261009/bb_manifest.json').read_text(encoding='utf-8'))
    assert not set(games)&{v['game'] for v in public['videos']}
    videos=[]
    for v in manifest['videos']:
        positive=sum(counts[(v['video_id'],f)]>0 for f in range(v['n_frames']))
        videos.append({**v,'split':'val' if v['game'] in val else 'train',
                       'game_frames':positive,'non_game_frames':v['n_frames']-positive,
                       'sample_frame_ids':list(range(0,v['n_frames'],5))})
    bb={'source':'bb_train_data.zip','train_games':sorted(set(games)-val),'val_games':sorted(val),
        'videos':videos,'labels':'player-only detector; scene label from nonempty GT; ReID key=(video_id,track_id)',
        'sample_stride':5,'public_validation_is_held_out':True}
with zipfile.ZipFile(ROOT.parent/'pp_train_data.zip') as z:
    docs=[(n,json.loads(z.read(n))) for n in z.namelist() if n.endswith('.json')]
    groups=defaultdict(list)
    for n,d in docs:groups[Path(n).parent.name].append((n,d))
    highres=[g for g,data in groups.items() if any(d['frame_width']>=1920 for _,d in data)]
    assert len(highres)>=2,'Need independent 1080p groups for validation'
    val={sorted(highres,key=rank)[0]}
    for g in sorted(groups,key=rank):
        if g not in highres:val.add(g)
        if len(val)==4:break
    videos=[]
    for group,data in sorted(groups.items()):
        for n,d in data:
            videos.append({'video_id':d['video_id'],'video_path':d['video_path'],'annotation_path':n,
                           'source_group':group,'split':'val' if group in val else 'train',
                           'width':d['frame_width'],'height':d['frame_height'],'n_frames':d['num_frames'],
                           'table_annotation_frames':sum(any(a['label']=='table' and a['bbox_xyxy'] for a in f['annotations']) for f in d['frames']),
                           'sample_frame_ids':list(range(0,d['num_frames'],5))})
    pp={'source':'pp_train_data.zip','train_source_groups':sorted(set(groups)-val),'val_source_groups':sorted(val),
        'videos':videos,'direct_contact_labels_available':False,'first_training_target':'table location',
        'contact_label_requirement':'derive reviewed contact/non-contact temporal examples; do not use public GT for training'}
for name,data in [('basketball',bb),('pingpang',pp)]:
    (OUT/(name+'_training_split.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(name,{split:sum(v['split']==split for v in data['videos']) for split in ['train','val']})
print('BB_SCENE_FRAME_COUNTS',dict(Counter({k:sum(v[k] for v in bb['videos']) for k in ['game_frames','non_game_frames']})))
print('SOURCE_GROUP_DISJOINTNESS_AND_PUBLIC_EXCLUSION_VERIFIED')
