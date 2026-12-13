"""Video-level tracking with calibrated scene filtering and appearance reconnection."""
from pathlib import Path
import json,cv2,numpy as np
from core.types import Track
from .baseline import Solution as Baseline,CLF_MEAN,CLF_STD
from .half_reid_encoder import Encoder
from .robust_sequence_tracker import track_sequence

class Solution(Baseline):
    def prepare(self,context):
        super().prepare(context)
        directory=Path(__file__).resolve().parent
        self.encoder=Encoder(directory/'weights/reid_half.onnx',flip=False)
        self.options=json.loads((directory/'configs/sequence.json').read_text(encoding='utf-8'))
        _,_,self.clf_height,self.clf_width=self._clf.get_inputs()[0].shape
        context.info['association']='robust_visual_prototype_active_time_stitch'
        context.info['reset_after_pause']=False
        context.info['scene_threshold_source']='held_out_training_games'
        context.info['scene_inference']='every_frame_original_and_horizontal_flip_mean'
        context.info['online_appearance_weight']=self.options['online_weight']
        context.info['appearance_stride']=2
        context.info['appearance_model']='resnet18_192_half'
        context.info['appearance_flip']=False
        context.info['appearance_device']='cuda'

    def reset(self,meta):
        super().reset(meta)
        self.frames=[];self.boxes=[];self.appearance=[];self.probability=[]

    def process_frame(self,frame,meta):
        fid=meta['frame_id']
        image=cv2.resize(frame,(self.clf_width,self.clf_height)).astype(np.float32)/255.
        image=np.ascontiguousarray(((image-CLF_MEAN)/CLF_STD).transpose(2,0,1)[None])
        probability=float(self._clf.run(None,{self._clf_in:image})[0][0,0])
        reflected=float(self._clf.run(None,{self._clf_in:np.ascontiguousarray(image[...,::-1])})[0][0,0])
        self.probability.append((probability+reflected)/2)
        boxes=self.det.detect(frame)
        appearance=self.encoder.encode(frame,boxes) if fid%2==0 else np.zeros((len(boxes),self.encoder.dim),np.float32)
        self.frames.append(np.full(len(boxes),fid,np.int32));self.boxes.append(boxes.copy());self.appearance.append(appearance)
        return []

    def finish_video(self,meta):
        if not self.frames:return []
        rows,_=track_sequence(np.concatenate(self.frames),np.concatenate(self.boxes),np.concatenate(self.appearance),np.array(self.probability),self.options)
        return [Track(row['frame_id'],row['track_id'],tuple(row['bbox'])) for row in rows]
