"""Table localization using CPU ONNX; input pixels only, without annotations."""
import numpy as np
from .ort_backend import ort
from .table_box_decoder import PlayerDetector

class TableLocator:
    def __init__(self,path):
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        options.add_session_config_entry('session.inter_op.allow_spinning','0')
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        name=self.session.get_inputs()[0].name
        self.detector=PlayerDetector(lambda x:self.session.run(None,{name:x})[0],input_size=(640,640),
                                    classes=[0],layout='e2e',conf_th=.1,top_k=1)
    def locate(self,frame_rgb):
        detections=self.detector.detect(frame_rgb)
        if not len(detections):return None
        box=detections[0,:4].copy();h,w=frame_rgb.shape[:2]
        if box[2]-box[0]<.1*w or box[3]-box[1]<.02*h:return None
        return box
