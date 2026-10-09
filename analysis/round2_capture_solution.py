"""Diagnostic runner: capture visual detections and appearance, without reading labels."""
from pathlib import Path
import cv2
import numpy as np
from core.types import Track
from .baseline import Solution as Baseline,CLF_W,CLF_H,CLF_MEAN,CLF_STD
from .reid_encoder import Encoder

class Solution(Baseline):
    def prepare(self,context):
        super().prepare(context)
        self.encoder=Encoder(Path(__file__).resolve().parent/'weights/reid.onnx')
        self.output=Path(context.output_dir)
        self.video_index=0
        context.info['diagnostic_visual_capture']=True

    def reset(self,meta):
        super().reset(meta)
        self.frames=[];self.detections=[];self.embedding=[];self.probabilities=[]
        self.baseline_gate=[]

    def process_frame(self,frame,meta):
        fid=meta['frame_id']
        small=cv2.resize(frame,(CLF_W,CLF_H))
        x=small.astype(np.float32)/255.
        x=np.ascontiguousarray(((x-CLF_MEAN)/CLF_STD).transpose(2,0,1)[None])
        probability=float(self._clf.run(None,{self._clf_in:x})[0][0,0])
        non_game=super()._is_non_game(frame)
        dets=self.det.detect(frame)
        features=self.encoder.encode(frame,dets) if fid%5==0 else np.zeros((len(dets),576),np.float32)
        self.frames.append(np.full(len(dets),fid,np.int32));self.detections.append(dets.copy());self.embedding.append(features)
        self.probabilities.append(probability);self.baseline_gate.append(non_game)
        if non_game:return []
        return [Track(fid,tid,tuple(float(x) for x in box)) for tid,box in self.tracker.update(dets)]

    def finish_video(self,meta):
        path=self.output/f'visual_capture_{self.video_index:02d}.npz'
        np.savez_compressed(path,frames=np.concatenate(self.frames),dets=np.concatenate(self.detections),
                            embeddings=np.concatenate(self.embedding),non_game_probability=np.array(self.probabilities),
                            baseline_gate=np.array(self.baseline_gate),video_id=np.array(meta.video_id))
        self.video_index+=1
        return []
