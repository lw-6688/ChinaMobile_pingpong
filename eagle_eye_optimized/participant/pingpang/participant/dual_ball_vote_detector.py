"""Run original and reflected heatmaps concurrently on two assigned GPUs."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .ball_detector import IN_H,IN_W
from .ball_vote_detector import VotingBallDetector,fuse

class DualBallDetector(VotingBallDetector):
    def __init__(self, *args, reflected_infer, reflected_device=1, **kwargs):
        super().__init__(*args,**kwargs)
        self.reflected_infer=reflected_infer
        self.reflected_device = reflected_device
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"reflected_gpu{reflected_device}")

    def _reflected(self,array):
        if self.reflected_device is None:
            return self.reflected_infer(array)[0][..., ::-1].copy()
        import torch
        with torch.cuda.device(self.reflected_device):
            return self.reflected_infer(array)[0][..., ::-1].copy()

    def detect(self,frame_rgb,orig_w,orig_h):
        self.frame+=1;self.width=orig_w;self.height=orig_h
        self._buf.append(self._normalize(frame_rgb));self._buf=self._buf[-3:]
        np.concatenate(self._buf,axis=0,out=self._input_buffer[0])
        future=self.pool.submit(self._reflected,np.ascontiguousarray(self._input_buffer[...,::-1]))
        original=self._infer(self._input_buffer)[0].copy()
        reflected=future.result()
        for channel in range(3):
            fid=self.frame-2+channel
            if fid>=0:
                self.pending.setdefault(fid,{})[channel]=original[channel]
                self.pending[fid][channel+3]=reflected[channel]
        fid=self.frame-2
        if fid<0:return None
        point=fuse(self.pending.pop(fid),orig_w,orig_h,'gap_fill')
        if point is not None:point['frame_id']=fid
        return point
