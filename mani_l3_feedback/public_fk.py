import numpy as np
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET
class FK:
 def __init__(self,path,names):
  self.names=names;self.joints=[]
  for j in ET.parse(path).getroot().findall('joint'):
   o=j.find('origin');xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ') if o is not None else np.zeros(3);rpy=np.fromstring(o.get('rpy','0 0 0'),sep=' ') if o is not None else np.zeros(3)
   t=np.eye(4);t[:3,:3]=R.from_euler('xyz',rpy).as_matrix();t[:3,3]=xyz
   axis=j.find('axis');axis=np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.array([1,0,0])
   self.joints.append((j.get('name'),j.get('type'),j.find('parent').get('link'),j.find('child').get('link'),t,axis))
 def __call__(self,q):
  values=dict(zip(self.names,q));children={j[3] for j in self.joints};parents={j[2] for j in self.joints};poses={p:np.eye(4) for p in parents-children}
  for p in poses:poses[p][0,3]=-.4
  pending=self.joints.copy()
  while pending:
   for j in pending[:]:
    name,typ,parent,child,origin,axis=j
    if parent not in poses:continue
    motion=np.eye(4)
    if typ in ('revolute','continuous'):motion[:3,:3]=R.from_rotvec(axis*values.get(name,0.)).as_matrix()
    elif typ=='prismatic':motion[:3,3]=axis*values.get(name,0.)
    poses[child]=poses[parent]@origin@motion;pending.remove(j)
  return poses
