"""RGB silhouette measurements, calibrated by public fixed camera specifications.
ROIs are human image priors from the two development reset images, never simulator poses.
"""
import cv2
import numpy as np
SPEC={'front_camera':([2.5,0,1.8],[0,0,.2]),'left_camera':([0,-2.2,1.8],[0,0,0]),'top_camera':([0,0,3],[0,0,0])}
def basis(name,shape):
 pos,look=map(lambda x:np.array(x,float),SPEC[name]);f=look-pos;f/=np.linalg.norm(f);u=np.array([0,1,0.]) if name=='top_camera' else np.array([0,0,1.]);r=np.cross(f,u);r/=np.linalg.norm(r);u=np.cross(r,f)
 return pos,f,r,u,.5*shape[0]/np.tan(np.deg2rad(15))
def ray(name,uv,shape):
 p,f,r,u,fl=basis(name,shape);d=f+(uv[0]-shape[1]/2)/fl*r-(uv[1]-shape[0]/2)/fl*u;return p,d/np.linalg.norm(d)
def project(name,p,shape):
 c,f,r,u,fl=basis(name,shape);v=p-c;z=v@f
 return np.array([shape[1]/2+fl*(v@r)/z,shape[0]/2-fl*(v@u)/z])
def detect(im,name,kind,prior=None):
 # Dark, near-neutral pen material; wood shadows retain a warm color cast.
 f=im.astype(float);mx=f.max(2);mn=f.min(2);mask=(mx<125)&((mx-mn)<18)&(mx>12)
 h,w=im.shape[:2];roi=np.zeros((h,w),np.uint8)
 boxes={'front_camera':{'pen':(292,240,345,350),'target':(415,10,620,245)},'left_camera':{'pen':(365,184,482,225),'target':(245,0,420,117)},'top_camera':{'pen':(275,297,430,339),'target':(130,0,310,200)}}
 if prior is None:x0,y0,x1,y1=boxes[name][kind]
 else:
  x,y=prior;x0,y0,x1,y1=int(x-65),int(y-55),int(x+65),int(y+55)
 roi[max(0,y0):min(h,y1),max(0,x0):min(w,x1)]=1
 mask=(mask*roi).astype(np.uint8);mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 n,labels,stats,cents=cv2.connectedComponentsWithStats(mask)
 candidates=[]
 for i in range(1,n):
  if stats[i,4]<14 or stats[i,4]>6000:continue
  pts=np.argwhere(labels==i)[:,::-1].astype(float);center=pts.mean(0);_,s,v=np.linalg.svd(pts-center,full_matrices=False)
  elong=s[0]/max(s[1],1.)
  if elong<3.5:continue
  score=stats[i,4]*min(elong,8)
  if prior is not None:score/=1+np.linalg.norm(center-prior)/15
  candidates.append((score,pts,center,v[0],elong))
 if not candidates:return None
 _,pts,c,v,elong=max(candidates,key=lambda x:x[0]);extent=np.percentile((pts-c)@v,[2,98]);ends=c+extent[:,None]*v
 return {'uv':c,'ends':ends,'pixels':len(pts),'elongation':elong}
def measure(rgb,kind='pen',prior=None):
 views={k:detect(rgb[k],k,kind,None if prior is None else project(k,prior,rgb[k].shape)) for k in SPEC};lines=[];normals=[]
 for k,v in views.items():
  if v is None:continue
  p,d=ray(k,v['uv'],rgb[k].shape);lines.append((p,d))
  _,d1=ray(k,v['ends'][0],rgb[k].shape);_,d2=ray(k,v['ends'][1],rgb[k].shape);n=np.cross(d1,d2);n/=max(np.linalg.norm(n),1e-8);normals.append(n)
 if len(lines)<2:return {'valid':False,'position':None,'axis':None,'views':views}
 aa=[np.eye(3)-np.outer(d,d) for p,d in lines];p=np.linalg.lstsq(np.concatenate(aa),np.concatenate([a@x[0] for a,x in zip(aa,lines)]),rcond=None)[0]
 residual=float(np.sqrt(np.mean([np.linalg.norm(a@(p-x[0]))**2 for a,x in zip(aa,lines)])))
 _,s,v=np.linalg.svd(normals);axis=v[-1];axis*=1 if axis[0]>=0 else -1
 return {'valid':residual<.025,'position':p,'axis':axis,'residual':residual,'views':views}
def features(o,pen,target):
 p=pen['position'] if pen['valid'] else np.zeros(3);a=target['axis'] if target['valid'] else np.zeros(3)
 return np.r_[p-o.fk['link7'][:3,3],a,o.qpos,o.qvel*.05,float(pen['valid']),float(target['valid'])].astype(np.float32)

def shaft_reset(rgb,coarse):
 """Fit the unobscured forward shaft, excluding the clip. ROIs from dev RGB.
 This refinement is specific to the observed native reset, not a hidden pose lookup.
 """
 normals=[];lines=[];views={}
 for k,box in [('left_camera',(397,194,453,222)),('top_camera',(348,302,408,335))]:
  im=rgb[k];x0,y0,x1,y1=box;crop=im[y0:y1,x0:x1].astype(float);mx=crop.max(2);mn=crop.min(2);mask=((mx<95)&((mx-mn)<15)&(mx>12)).astype('uint8');n,l,s,c=cv2.connectedComponentsWithStats(mask)
  if n<2:return coarse
  j=1+np.argmax(s[1:,4]);pts=np.argwhere(l==j)[:,::-1].astype(float)+[x0,y0]
  if len(pts)<40:return coarse
  cent=pts.mean(0);_,sv,u=np.linalg.svd(pts-cent,full_matrices=False);ends=cent+np.percentile((pts-cent)@u[0],[5,95])[:,None]*u[0];org,d=ray(k,cent,im.shape);_,d1=ray(k,ends[0],im.shape);_,d2=ray(k,ends[1],im.shape);normal=np.cross(d1,d2);normal/=max(np.linalg.norm(normal),1e-8);normals.append(normal);lines.append((org,d));views[k]={'uv':cent,'ends':ends,'pixels':len(pts)}
 _,_,v=np.linalg.svd(normals);axis=v[-1];axis*=np.sign(axis[0]);aa=[np.eye(3)-np.outer(d,d) for p,d in lines];cap=np.linalg.lstsq(np.concatenate(aa),np.concatenate([a@x[0]for a,x in zip(aa,lines)]),rcond=None)[0];residual=float(np.sqrt(np.mean([np.linalg.norm(a@(cap-x[0]))**2 for a,x in zip(aa,lines)])))
 if not coarse['valid'] or residual>.015:return coarse
 center=cap+axis*((coarse['position'][0]-cap[0])/max(axis[0],.1))
 return {'valid':True,'position':center,'axis':axis,'residual':residual,'views':views,'source':'reset_RGB_shaft_only','cap':cap}

def direction_measure(rgb,kind='target',prior=None):
 """Orientation confidence uses image lines, not centroid correspondence.
 Clipped views can have incompatible centroids while retaining a useful axis.
 """
 m=measure(rgb,kind,prior);normals=[];kept={}
 for k,v in m['views'].items():
  if v is None or v['pixels']<150:continue
  _,d1=ray(k,v['ends'][0],rgb[k].shape);_,d2=ray(k,v['ends'][1],rgb[k].shape);n=np.cross(d1,d2);n/=max(np.linalg.norm(n),1e-8);normals.append(n);kept[k]=v
 if len(normals)<2:return {**m,'valid':False,'direction_views':list(kept)}
 _,s,v=np.linalg.svd(normals);axis=v[-1];axis*=1 if axis[0]>=0 else -1;err=float(np.sqrt(np.mean(np.square(np.array(normals)@axis))))
 lines=[ray(k,v['uv'],rgb[k].shape) for k,v in kept.items()];aa=[np.eye(3)-np.outer(d,d) for p,d in lines];pos=np.linalg.lstsq(np.concatenate(aa),np.concatenate([a@line[0] for a,line in zip(aa,lines)]),rcond=None)[0];res=float(np.sqrt(np.mean([np.linalg.norm(a@(pos-line[0]))**2 for a,line in zip(aa,lines)])))
 return {**m,'valid':bool(s[1]>.08 and err<.06),'position':pos,'residual':res,'axis':axis,'direction_residual':err,'direction_views':list(kept)}

def held_direction(o,prior=None):
 w=o.fk['link7'][:3,3]
 if prior is None:
  priors=[w+np.array(v) for v in [[.25,.15,-.08],[.22,.13,-.07],[.26,.16,-.04],[.26,.16,-.12],[.22,.16,-.12]]]
 else:
  priors=[prior+np.array(v) for v in [[0,0,0],[.02,.02,0],[-.02,-.02,0],[0,0,.025],[0,0,-.025]]]
 candidates=[direction_measure(o.rgb,'pen',p) for p in priors];valid=[]
 for m,p in zip(candidates,priors):
  if m['valid'] and m['position'] is not None and .10<np.linalg.norm(m['position']-w)<.45 and np.linalg.norm(m['position']-p)<.18 and m.get('residual',1)<.065:valid.append(m)
 if not valid:return {**candidates[0],'valid':False}
 return min(valid,key=lambda m:m['residual']+.2*m.get('direction_residual',1))
