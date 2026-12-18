"""Offline probes. Mocked media API does not start a service or transmit files."""
import sys,json,tempfile,threading,time
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'participant/pingpang'),str(root/'eagle_eye/service'),str(root)]
import server,sessions as s
from participant.solution_v6 import Solution
from participant.ball_vote_detector import fuse
from check import verify
for w in (1920,1280,960):
    q=w/1920
    v=SimpleNamespace(width=w,height=int(1080*q),n_frames=15,angle='0')
    a=Solution()
    a.detector=SimpleNamespace(reset=lambda:None,flush=lambda:[])
    cfg=root/'participant/pingpang/participant/configs'
    a.motion_params=json.loads((cfg/'contact.json').read_text())
    a.table_margin=json.loads((cfg/'table.json').read_text())['normalized_edge_margin']
    a.reset(v)
    a.table_boxes=[(0,np.array([250,400,1650,950])*q,w,v.height)]
    a.trajectory=[(i,(700+20*i)*q,(700-8*abs(i-7))*q,.99) for i in range(15)]
    assert [e.frame_id for e in a.finish_video(v)]==[7]
    a.trajectory=[(i,x,y-540*q,c) for i,x,y,c in a.trajectory]
    assert not a.finish_video(v)
print('PASS: scaled turns, off-table with box')
heat=np.zeros((288,512),np.float32)
heat[100,100]=.98
heat[100,400]=.97
assert abs(fuse({1:heat},512,288,'gap_fill')['x']-100)<0.01
print('PASS: separated heat peaks')
m=object.__new__(s.SessionManager)
m.lock=threading.RLock()
m.state='running'
m.config=server.load_config(root/'eagle_eye/service/config.json')
m.session_id='test'
m.recording={'active':False}
m.upload={}
m.upload_serial=0
with tempfile.TemporaryDirectory() as d:
    m.session_dir=Path(d)
    with patch.object(s,'media_request',return_value=(200,{})):
        assert m.start_recording()[0]
        assert m._recording_status_locked()['phase']=='pending'
        for i in range(3):(m._recording_dir()/f'clip{i}.mp4').write_bytes(b'123')
        assert m._recording_status_locked()['phase']=='writing'
        m.recording['growth_at']=time.time()-15
        assert m._recording_status_locked()['phase']=='stalled'
    with patch.object(s,'media_request',return_value=(0,{})):
        assert not m.stop_recording()[0] and m.recording['active']
    with patch.object(s,'media_request',return_value=(200,{})):
        assert m.stop_recording()[0]
    m.config['cloud']['url']='http://localhost'
    with patch.object(s.threading,'Thread') as t:
        assert not m.start_upload()[0]
        assert not m.start_upload(filename='../clip0.mp4')[0]
        assert m.start_upload(filename='clip0.mp4')[0]
        assert t.call_args.kwargs['args'][3].name=='clip0.mp4'
    print('PASS: pending/growing/stalled, stop failure, segment selection')
    (Path(d)/'run_status.json').write_text(json.dumps({'status':'ok','videos':[{'status':'skipped'}]*4}))
    try:verify(Path(d),root/'tests/cases/manifest.json')
    except ValueError:pass
    else:raise AssertionError('Skipped videos accepted')
    print('PASS: rejected incomplete evaluation')
