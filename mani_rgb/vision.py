"""Color/geometry estimates from official RGB only; no simulator labels.
Static pinhole calibration is the published official camera configuration.
Missing/occluded measurements are returned as missing, never replaced with truth.
"""
import numpy as np
CAMERA_SPEC={'top_camera':([0,0,3],[0,0,0]),'front_camera':([2.5,0,1.8],[0,0,.2]),'left_camera':([0,-2.2,1.8],[0,0,0])}
def masks(im):
 x=im.astype(float);r,g,b=x[...,0],x[...,1],x[...,2]
 return {'tool':(b>1.25*r)&(b>1.08*g)&(b>65)&(g>40),
 'cube':(r>1.22*g)&(g>1.35*b)&(r>180)&(g>115),
 'target':(r>1.7*g)&(r>1.7*b)&(r>130)}
def measurement(im,kind):
 import cv2
 m=masks(im)[kind].astype(np.uint8)
 n,labels,stats,cent=cv2.connectedComponentsWithStats(m)
 indices=[i for i in range(1,n) if stats[i,4]>=5]
 if not indices:return None
 indices=sorted(indices,key=lambda i:stats[i,4],reverse=True)[:2 if kind=='tool' else 1]
 weights=np.array([stats[i,4] for i in indices]);p=np.average(cent[indices],axis=0,weights=weights)
 return {'uv':p,'pixels':int(weights.sum())}
def ray(name,uv,shape):
 pos,look=[np.asarray(x,dtype=float) for x in CAMERA_SPEC[name]];forward=look-pos;forward/=np.linalg.norm(forward)
 up=np.array([0,1,0.]) if name=='top_camera' else np.array([0,0,1.])
 right=np.cross(forward,up);right/=np.linalg.norm(right);up=np.cross(right,forward)
 h,w=shape[:2];f=.5*h/np.tan(np.deg2rad(15));d=forward+(uv[0]-w/2)/f*right-(uv[1]-h/2)/f*up;d/=np.linalg.norm(d)
 return pos,d

def estimate(rgb,kind='tool'):
 observations={k:measurement(rgb[k],kind) for k in CAMERA_SPEC}
 lines=[ray(k,m['uv'],rgb[k].shape) for k,m in observations.items() if m is not None]
 if len(lines)<2:return {'valid':False,'views':observations,'position':None,'residual':None}
 aa=[np.eye(3)-np.outer(d,d) for p,d in lines];bb=[a@p for a,(p,d) in zip(aa,lines)]
 pos=np.linalg.lstsq(np.concatenate(aa),np.concatenate(bb),rcond=None)[0]
 err=float(np.sqrt(np.mean([np.linalg.norm(a@(pos-p))**2 for a,(p,d) in zip(aa,lines)])))
 if err>.025 and len(lines)==3:
  import itertools
  pairs=[]
  for i,j in itertools.combinations(range(3),2):
   candidate=np.linalg.lstsq(np.concatenate([aa[i],aa[j]]),np.concatenate([bb[i],bb[j]]),rcond=None)[0]
   residual=float(np.sqrt(np.mean([np.linalg.norm(aa[k]@(candidate-lines[k][0]))**2 for k in (i,j)])))
   pairs.append((residual,candidate))
  best=min(pairs,key=lambda x:x[0])
  if best[0]<.012:err,pos=best
 return {'valid':err<.045,'views':observations,'position':pos,'residual':err}

def features(o):
 e=estimate(o.rgb);p=e['position'] if e['valid'] else np.zeros(3)
 return np.r_[p-o.tcp_pos,o.tcp_pos,o.hand,float(e['valid'])].astype(np.float32)
