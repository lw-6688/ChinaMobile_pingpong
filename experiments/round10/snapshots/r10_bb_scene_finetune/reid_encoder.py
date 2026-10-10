"""CPU ONNX player appearance encoding; no data or labels are read at inference."""
import cv2,numpy as np
import onnxruntime as ort

class Encoder:
    def __init__(self,path):
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        options.add_session_config_entry('session.inter_op.allow_spinning','0')
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        self.input=self.session.get_inputs()[0].name
        self.mean=np.array([.485,.456,.406],np.float32)[None,:,None,None]
        self.std=np.array([.229,.224,.225],np.float32)[None,:,None,None]
        self.session.run(None,{self.input:np.zeros((1,3,128,64),np.float32)})
    def encode(self,frame,dets):
        if not len(dets):return np.empty((0,576),np.float32)
        h,w=frame.shape[:2];batch=np.empty((len(dets),3,128,64),np.float32)
        for i,box in enumerate(dets):
            x1,y1,x2,y2=box[:4];dx=(x2-x1)*.05;dy=(y2-y1)*.05
            left,top=max(0,int(np.floor(x1-dx))),max(0,int(np.floor(y1-dy)))
            right,bottom=min(w,int(np.ceil(x2+dx))),min(h,int(np.ceil(y2+dy)))
            if right<=left or bottom<=top:raise ValueError('Empty detector box for appearance encoding')
            crop=cv2.resize(frame[top:bottom,left:right],(64,128),interpolation=cv2.INTER_AREA)
            batch[i]=crop.transpose(2,0,1)/np.float32(255)
        batch=(batch-self.mean)/self.std
        return self.session.run(None,{self.input:np.ascontiguousarray(batch)})[0]
