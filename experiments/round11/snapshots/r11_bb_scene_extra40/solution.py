"""Pipeline detection on GPU0 with previous-frame appearance on GPU1."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,cv2,numpy as np
from .single_gpu_solution import Solution as Current
from .baseline import Solution as DetectorBaseline,CLF_MEAN,CLF_STD
from .half_reid_encoder import Encoder

class Solution(Current):
    def prepare(self,context):
        DetectorBaseline.prepare(self,context)
        directory=Path(__file__).resolve().parent
        self.encoder=Encoder(directory/'weights/reid_half.onnx',flip=False,device_id=1)
        self.options=json.loads((directory/'configs/sequence.json').read_text(encoding='utf-8'))
        _,_,self.clf_height,self.clf_width=self._clf.get_inputs()[0].shape
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='appearance_gpu1')
        self.pending=None
        context.info.update(association='robust_visual_prototype_active_time_stitch',
          scene_threshold_source='held_out_training_games',scene_inference='every_frame_original_and_horizontal_flip_mean',
          appearance_stride=2,appearance_model='resnet18_192_half',appearance_device='cuda:1',
          detector_device='cuda:0',gpu_execution='two_gpu_cross_frame_pipeline')

    def _collect(self):
        if self.pending is not None:
            index,future=self.pending;self.appearance[index]=future.result();self.pending=None

    def reset(self,meta):
        self._collect();super().reset(meta)

    def process_frame(self,frame,meta):
        fid=meta['frame_id']
        image=cv2.resize(frame,(self.clf_width,self.clf_height)).astype(np.float32)/255.
        image=np.ascontiguousarray(((image-CLF_MEAN)/CLF_STD).transpose(2,0,1)[None])
        probability=float(self._clf.run(None,{self._clf_in:image})[0][0,0])
        reflected=float(self._clf.run(None,{self._clf_in:np.ascontiguousarray(image[...,::-1])})[0][0,0])
        self.probability.append((probability+reflected)/2)
        boxes=self.det.detect(frame)
        self._collect()
        self.frames.append(np.full(len(boxes),fid,np.int32));self.boxes.append(boxes.copy())
        self.appearance.append(np.zeros((len(boxes),self.encoder.dim),np.float32))
        if fid%2==0:self.pending=(len(self.appearance)-1,self.pool.submit(self.encoder.encode,frame.copy(),boxes.copy()))
        return []

    def finish_video(self,meta):
        self._collect();return super().finish_video(meta)
