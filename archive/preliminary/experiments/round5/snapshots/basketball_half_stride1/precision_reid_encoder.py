"""Higher-resolution appearance inference; optional independently calibrated model ensemble."""
import cv2,numpy as np,onnxruntime as ort

def session(path,device):
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0');options.add_session_config_entry('session.inter_op.allow_spinning','0')
    providers=[('CUDAExecutionProvider',{'device_id':0}), 'CPUExecutionProvider'] if device=='cuda' else ['CPUExecutionProvider']
    result=ort.InferenceSession(str(path),sess_options=options,providers=providers)
    if device=='cuda':assert result.get_providers()[0]=='CUDAExecutionProvider','CUDA appearance backend unavailable'
    return result

class Encoder:
    def __init__(self,path,device='cpu',small_model=None):
        self.session=session(path,device);self.input=self.session.get_inputs()[0].name
        self.height,self.width=map(int,self.session.get_inputs()[0].shape[-2:])
        self.dim=int(self.session.get_outputs()[0].shape[-1])
        self.small=session(small_model,'cpu') if small_model is not None else None
        if self.small is not None:
            self.small_input=self.small.get_inputs()[0].name;self.dim+=int(self.small.get_outputs()[0].shape[-1])
        self.mean=np.array([.485,.456,.406],np.float32)[None,:,None,None]
        self.std=np.array([.229,.224,.225],np.float32)[None,:,None,None]
        self.session.run(None,{self.input:np.zeros((1,3,self.height,self.width),np.float32)})
    def encode(self,frame,dets):
        if not len(dets):return np.empty((0,self.dim),np.float32)
        h,w=frame.shape[:2];large=[];small=[]
        for box in dets:
            x1,y1,x2,y2=box[:4];dx=(x2-x1)*.05;dy=(y2-y1)*.05
            left,top=max(0,int(np.floor(x1-dx))),max(0,int(np.floor(y1-dy)))
            right,bottom=min(w,int(np.ceil(x2+dx))),min(h,int(np.ceil(y2+dy)));assert right>left and bottom>top
            crop=frame[top:bottom,left:right]
            large.append(cv2.resize(crop,(self.width,self.height),interpolation=cv2.INTER_AREA).transpose(2,0,1)/np.float32(255))
            if self.small is not None:small.append(cv2.resize(crop,(64,128),interpolation=cv2.INTER_AREA).transpose(2,0,1)/np.float32(255))
        batch=np.ascontiguousarray((np.asarray(large)-self.mean)/self.std)
        feature=self.session.run(None,{self.input:batch})[0]
        if self.small is not None:
            other=self.small.run(None,{self.small_input:np.ascontiguousarray((np.asarray(small)-self.mean)/self.std)})[0]
            feature=np.concatenate([feature,other],axis=1)/np.sqrt(np.float32(2))
        return feature
