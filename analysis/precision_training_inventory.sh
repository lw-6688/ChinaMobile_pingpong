set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
"$PY" - <<'PY'
import pathlib,json,importlib.util,subprocess,os,collections
for name in ['torch','torchvision','ultralytics','onnx','onnxruntime','av']:
    try:
        mod=__import__(name);print('LIBRARY',name,getattr(mod,'__version__','unknown'),getattr(mod,'__file__',None))
    except Exception as e:print('LIBRARY_ERROR',name,type(e).__name__,str(e)[:160])
root=pathlib.Path('/participant')
print('TOP_LEVEL',[p.name for p in root.iterdir() if p.is_dir()])
for rel in ['data','datasets','tools/train','tools/bb/clf_data','tools/pp']:
    p=root/rel
    if p.exists():print('DATA_PATH',str(p),[x.name for x in p.iterdir()][:16])
for p in root.rglob('*.pt'):
    if len(p.parts)<9:print('PRETRAINED_CHECKPOINT',str(p),p.stat().st_size)
p=root/'tools/bb/clf_data/labels.json'
if p.exists():
    labels=json.loads(p.read_text());vids=[]
    for it in labels:
        if it['video_id'] not in vids:vids.append(it['video_id'])
    va=set(vids[-8:]);tr=set(vids)-va
    game=lambda s:s.rsplit('_seg',1)[0]
    print('OLD_CLASSIFIER_SPLIT',{'items':len(labels),'videos':len(vids),'train_val_game_overlap':sorted({game(v) for v in tr}&{game(v) for v in va}),
                                  'class_counts':dict(collections.Counter(it['label'] for it in labels))})
print('CPU_AFFINITY',len(os.sched_getaffinity(0)))
for name in ['cpu.max','memory.max']:
    p=pathlib.Path('/sys/fs/cgroup')/name
    if p.exists():print('CGROUP_LIMIT',name,p.read_text().strip())
p=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
print('GPU_STATUS',p.returncode,p.stdout.strip(),p.stderr.strip())
PY
