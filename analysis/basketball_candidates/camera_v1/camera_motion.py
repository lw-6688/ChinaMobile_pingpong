"""Estimate camera movement from background pixels and transform track predictions."""
import cv2,numpy as np

class CameraMotion:
    def __init__(self):self.reset()
    def reset(self):self.previous=None;self.points=None;self.size=None
    def update(self,rgb,boxes):
        h,w=rgb.shape[:2];gray=cv2.cvtColor(cv2.resize(rgb,(320,180)),cv2.COLOR_RGB2GRAY)
        transform=None
        if self.previous is not None and self.size==(w,h) and self.points is not None:
            nxt,ok,error=cv2.calcOpticalFlowPyrLK(self.previous,gray,self.points,None,winSize=(21,21),maxLevel=3)
            if nxt is not None:
                keep=(ok[:,0]>0)&(error[:,0]<15)
                src=self.points[keep,0];dst=nxt[keep,0]
                if len(src)>=12:
                    mat,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2)
                    if mat is not None and inliers.sum()>=12 and inliers.mean()>=.6:
                        scale=np.linalg.norm(mat[0,:2]);angle=np.arctan2(mat[1,0],mat[0,0])
                        if .85<=scale<=1.15 and abs(angle)<.15 and np.linalg.norm(mat[:,2])<80:
                            conv=np.diag([w/320,h/180]);transform=np.empty((2,3));transform[:,:2]=conv@mat[:,:2]@np.linalg.inv(conv);transform[:,2]=conv@mat[:,2]
        mask=np.ones_like(gray,dtype=np.uint8)*255;mask[:27]=0;mask[153:]=0
        for b in boxes:
            x1,y1,x2,y2=b[:4];cv2.rectangle(mask,(max(0,int(x1*320/w)),max(0,int(y1*180/h))),
                                         (min(319,int(x2*320/w)),min(179,int(y2*180/h))),0,-1)
        self.points=cv2.goodFeaturesToTrack(gray,maxCorners=120,qualityLevel=.01,minDistance=8,mask=mask)
        self.previous=gray;self.size=(w,h)
        return transform
    @staticmethod
    def apply(tracker,mat):
        if mat is None:return
        rot=mat[:,:2];translation=mat[:,2];area=abs(np.linalg.det(rot))
        jac=np.eye(7);jac[:2,:2]=rot;jac[4:6,4:6]=rot;jac[2,2]=area;jac[6,6]=area
        for trk in tracker.tracks:
            x=trk.kf.x;x[:2]=rot@x[:2]+translation;x[4:6]=rot@x[4:6];x[2]*=area;x[6]*=area
            trk.kf.P=jac@trk.kf.P@jac.T
            trk.box=trk.kf.box()
