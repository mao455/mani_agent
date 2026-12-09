"""Visual grasp-and-turn program. Only legal observations enter the actor/program."""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation as R
from .vision import measure,features
NAMES=['joint1','joint2','joint3','joint4','joint5','joint6','joint7','1','5','9','12','0','4','8','13','2','6','10','14','3','7','11','15']
HAND_IDX=np.array([NAMES.index(str(i)) for i in range(16)])
class Actor(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(54,32),nn.Tanh(),nn.Linear(32,8));self.log_std=nn.Parameter(torch.full((8,),-.65));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return self.net(x)
 def save(self,path):torch.save({'protocol':'l2_official_rgb_v1','actor':self.state_dict()},path)
 @classmethod
 def load(cls,path):
  p=torch.load(path,map_location='cpu',weights_only=True);assert p['protocol']=='l2_official_rgb_v1'
  with torch.device('cpu'):m=cls()
  m.load_state_dict(p['actor']);m.eval();return m

def command(o,pos,rot,hand):
 t=o.fk['link7'];delta=R.from_matrix(rot@t[:3,:3].T).as_euler('xyz')
 a=np.r_[.25*(pos-t[:3,3])/.1,.2*delta/-.5,.24*(hand-o.qpos[HAND_IDX])/.1]
 return np.clip(a,-.45,.45).astype(np.float32)
class Program:
 def __init__(self,actor,fk,sample=None):self.actor=actor;self.fk=fk;self.sample=sample;self.initialized=False;self.decisions=[];self.residual=np.zeros(8)
 def act(self,o):
  if not self.initialized:
   self.pen=measure(o.rgb);self.target=measure(o.rgb,'target');self.x=features(o,self.pen,self.target)
   with torch.no_grad():mean=self.actor(torch.from_numpy(self.x)).numpy();std=self.actor.log_std.exp().numpy()
   self.z=mean if self.sample is None else mean+std*self.sample.standard_normal(8).astype(np.float32)
   self.decisions.append((0,self.x.copy(),self.z.copy()))
   z=np.tanh(self.z);self.rot=o.fk['link7'][:3,:3].copy();self.start=o.fk['link7'][:3,3].copy()
   self.hand=np.tile([0.,1.1+.5*z[3],.8+.5*z[4],.8+.5*z[4]],4);self.hand[12:]=[1.4+.5*z[5],0.,.6+.5*z[6],.8+.5*z[6]]
   q=o.qpos.copy();q[HAND_IDX]=self.hand;closed=self.fk(q);self.grasp_offset=(closed['index_tip_head'][:3,3]+closed['thumb_tip_head'][:3,3])/2-self.start
   self.point=(self.pen['position']-.105*self.pen['axis']) if self.pen['valid'] else self.start+self.grasp_offset
   self.goal=self.point-self.grasp_offset+np.array([0,0,-.025])+z[:3]*np.array([.07,.07,.06]);self.turn=self.rot.copy()
   if self.pen['valid'] and self.target['valid']:
    a=self.pen['axis'];b=self.target['axis'];b=b if a@b>=0 else -b;axis=np.cross(a,b);angle=np.arctan2(np.linalg.norm(axis),a@b);axis/=max(np.linalg.norm(axis),1e-6);self.turn=(R.from_rotvec(axis*angle*(.8+.4*z[7]))*R.from_matrix(self.rot)).as_matrix()
   self.initialized=True
  i=o.step
  if i<45:phase='approach';p=self.goal+np.array([0,0,.12]);h=np.zeros(16);rot=self.rot
  elif i<90:phase='descend';p=self.goal;h=np.zeros(16);rot=self.rot
  elif i<140:phase='grasp_RL';p=self.goal;h=self.hand*min(1.,(i-90)/30);rot=self.rot
  elif i<195:phase='lift_RL';p=self.goal+np.array([0,0,.16]);h=self.hand;rot=self.rot
  else:
   phase='turn_RL';p=self.goal+np.array([0,0,.16]);h=self.hand
   delta=R.from_matrix(self.turn@self.rot.T).as_rotvec();rot=R.from_rotvec(delta*min(1.,(i-195)/55)).as_matrix()@self.rot
  if 90<=i<195 and i%15==0:
   current=measure(o.rgb);x=features(o,current,self.target)
   with torch.no_grad():mean=self.actor(torch.from_numpy(x)).numpy();std=self.actor.log_std.exp().numpy()
   latent=mean if self.sample is None else mean+std*self.sample.standard_normal(8).astype(np.float32)
   self.residual=np.tanh(latent);self.decisions.append((i,x.copy(),latent.copy()))
  if i>=90:
   p=p+self.residual[:3]*.02;h=h.copy();h[[1,5,9]]+=self.residual[3]*.2;h[[2,3,6,7,10,11]]+=self.residual[4]*.2;h[12]+=self.residual[5]*.2;h[14:]+=self.residual[6]*.2
  a=command(o,p,rot,h)
  return a,{'phase':phase,'latent':self.z,'online_residual':self.residual,'goal':p,'hand_reference':h,'target_visual_axis':self.target['axis'],'pen_visual_initial':self.pen['position'],'pen_valid':self.pen['valid'],'target_valid':self.target['valid']}
