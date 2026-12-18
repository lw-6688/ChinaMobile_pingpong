from pathlib import Path
import importlib.util
import numpy as np
root=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=module('original_ball',root/'candidate/ball_detector.py')
new=module('buffered_ball',root/'pingpang_buffered/ball_detector.py')
class Recorder:
    def __init__(self):self.inputs=[]
    def __call__(self,x):
        self.inputs.append(x.copy())
        out=np.zeros((1,3,288,512),np.float32);out[0,1,50,100]=.9;return out
a,b=Recorder(),Recorder();first=old.BallDetector(a,'unused.onnx');second=new.BallDetector(b,'unused.onnx')
rng=np.random.default_rng(123)
for video in range(2):
    first.reset();second.reset()
    for frame in range(5):
        rgb=rng.integers(0,256,(360,640,3),np.uint8)
        assert first.detect(rgb,640,360)==second.detect(rgb,640,360)
        assert np.array_equal(a.inputs[-1],b.inputs[-1])
print('EXACT_BALL_INPUT_SEQUENCE_AND_RESET_EQUIVALENCE_PASSED')
