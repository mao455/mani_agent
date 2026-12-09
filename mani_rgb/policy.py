"""Frozen visual macro-action actor and proprioceptive tracking skill."""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
from .vision import features,estimate
class Actor(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(23,32),nn.Tanh(),nn.Linear(32,7));self.log_std=nn.Parameter(torch.full((7,),-.5))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return self.net(x)
 @classmethod
 def load(cls,path):
  payload=torch.load(path,map_location='cpu',weights_only=True)
  if payload['protocol']!='official_rgb_v1':raise ValueError('checkpoint protocol mismatch')
  with torch.device('cpu'):model=cls()
  model.load_state_dict(payload['actor']);model.eval();return model
 def save(self,path):torch.save({'protocol':'official_rgb_v1','actor':self.state_dict()},path)

def command(o,position,quaternion,hand,gain=.25):
 rot=Rotation.from_quat(quaternion[[1,2,3,0]])*Rotation.from_quat(o.tcp_quat[[1,2,3,0]]).inv()
 action=np.r_[gain*(position-o.tcp_pos)/.1,gain*rot.as_euler('xyz')/-.5,gain*(hand-o.hand)/.1]
 return np.clip(action,-.35,.35).astype(np.float32)

class Program:
 """Each call consumes permitted input only. Training/evaluation use this same program."""
 def __init__(self,actor,latent=None,config=None):
  self.actor=actor;self.latent=latent;self.config=config or {};self.initialized=False;self.goal=None;self.phase='settle';self.last=None
 def act(self,o):
  step=round(o.time/.05)
  if not self.initialized:
   self.q=o.tcp_quat.copy();self.start=o.tcp_pos.copy();self.initialized=True
  if step<20:return command(o,self.start,self.q,np.zeros(16)),{'phase':'settle'}
  if self.goal is None:
   x=features(o)
   if self.latent is None:
    with torch.no_grad():self.latent=self.actor(torch.from_numpy(x)).numpy()
   z=np.tanh(self.latent)
   v=estimate(o.rgb)
   if not v['valid']:return np.zeros(22,dtype=np.float32),{'phase':'vision_missing'}
   self.tool=v['position'].copy();base=np.array(self.config.get('offset',[-.16,.15,.11]))
   self.goal=self.tool+base+z[:3]*np.array([.08,.07,.06])
   self.hand=np.tile([0.,.8+.4*z[3],.8+.4*z[3],.8+.4*z[3]],4)
   self.hand[12:]=[1.2+.6*z[4],0.,.5+.5*z[5],.7+.5*z[5]]
   delta=Rotation.from_euler('x',z[6]*.6)
   q=(delta*Rotation.from_quat(self.q[[1,2,3,0]])).as_quat();self.q=q[[3,0,1,2]]
  if step<65:
   self.phase='approach';p=self.goal+np.array([0,0,.08]);hand=np.zeros(16)
  elif step<100:
   self.phase='descend';p=self.goal;hand=np.zeros(16)
  elif step<145:
   self.phase='close';p=self.goal;hand=self.hand*min(1.,(step-100)/25.)
  elif step<210:
   self.phase='lift';p=self.goal+np.array([0,0,.18]);hand=self.hand
  else:
   p=self.goal+np.array([0,0,.18]);hand=self.hand.copy()
   c=estimate(o.rgb,'cube');v=estimate(o.rgb);target=estimate(o.rgb,'target')
   self.phase='vision_hold'
   if c['valid'] and v['valid']:
    if not hasattr(self,'cube_reference'):self.cube_reference=c['position'].copy()
    desired=v['position'].copy()
    if step<290:
     self.phase='above_cube';desired=c['position']+np.array([0,0,.09])
    elif step<360:
     self.phase='tip_approach';desired=c['position']+np.array([0,0,.005])
    else:
     # Flexion only: do not accidentally abduct index/middle/ring MCP joints.
     hand[[1,2,3,5,6,7,9,10,11]]+=.4
     hand[[14,15]]+=.5
     if step<410:
      self.phase='pinch_hold';desired=self.cube_reference+np.array([0,0,.005])
     elif step<460:
      self.phase='pinch_lift';desired=self.cube_reference+np.array([0,0,.12])
     elif c['position'][2]>self.cube_reference[2]+.045 and target['valid']:
      self.phase='carry_to_target';desired=target['position']+np.array([0,0,.22])
      if np.linalg.norm((c['position']-target['position'])[:2])<.04:
       self.phase='place';desired=target['position']+np.array([0,0,.04])
     else:
      # Failed visual lift: retry approach/closure, not an unverified carry.
      self.phase='retry_tip_approach' if step<520 else 'retry_pinch_lift'
      desired=c['position']+np.array([0,0,.005]) if step<520 else self.cube_reference+np.array([0,0,.12])
    if v['position'][2]>self.tool[2]+.06:
     p=o.tcp_pos+np.clip(desired-v['position'],-.06,.06)
  self.last={'phase':self.phase,'goal':p.tolist(),'hand':hand.tolist(),'latent':np.asarray(self.latent).tolist()}
  return command(o,p,self.q,hand),self.last
