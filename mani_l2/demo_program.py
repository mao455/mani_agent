"""Legal official demonstration grasp prefix, followed by a live RGB goal.
Only the explicitly whitelisted qpos/actions artifact is loaded.
"""
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation as R
from .policy import HAND_IDX,command
from .vision import measure,features,shaft_reset,direction_measure,held_direction
CONFIG={'demo_path':str(Path(__file__).resolve().parent/'assets/grasp_prefix.npz'),'prefix':180,'track_reference':False,'lift':.12,'turn':False}
class Program:
 def __init__(self,actor,fk,sample=None):
  self.actor=actor;self.fk=fk;self.sample=sample;self.cfg=CONFIG.copy();self.data=np.load(self.cfg['demo_path']);self.actions=self.data['actions'];self.qref=self.data['qpos'];self.initialized=False;self.decisions=[];self.z=np.zeros(8);self.end=None
 def act(self,o):
  if not self.initialized:
   self.pen=shaft_reset(o.rgb,measure(o.rgb));self.target=direction_measure(o.rgb,'target');x=features(o,self.pen,self.target)
   self.z=np.zeros(8,dtype=np.float32);self.initialized=True
  i=o.step
  if i>=195 and i%15==0:
   current=held_direction(o);x=features(o,current,self.target)
   with torch.no_grad():mu=self.actor(torch.from_numpy(x)).numpy();std=self.actor.log_std.exp().numpy()
   self.z=np.zeros(8,dtype=np.float32);self.z[5:]=mu[5:] if self.sample is None else mu[5:]+std[5:]*self.sample.standard_normal(3).astype(np.float32);self.decisions.append((i,x.copy(),self.z.copy()))
  v=np.tanh(self.z)
  if i<self.cfg['prefix']:
   q=self.qref[min(i+1,len(self.qref)-1)].astype(float);f=self.fk(q);p=f['link7'][:3,3];rot=f['link7'][:3,:3];h=q[HAND_IDX]
   if self.cfg['track_reference']:a=command(o,p,rot,h)
   else:a=np.clip(self.actions[i],-1,1).copy()
   if i>=130:a[:3]+=v[:3]*.015;a[6:]+=np.tile([0,v[3]*.025,v[4]*.025,0],4)
   phase='official_demo_grasp_prefix'
  else:
   if self.end is None:
    x=features(o,self.pen,self.target)
    with torch.no_grad():mu=self.actor(torch.from_numpy(x)).numpy();std=self.actor.log_std.exp().numpy()
    self.z=np.zeros(8,dtype=np.float32);self.z[5:]=mu[5:] if self.sample is None else mu[5:]+std[5:]*self.sample.standard_normal(3).astype(np.float32);self.decisions.append((i,x.copy(),self.z.copy()));v=np.tanh(self.z)
    self.end=o.fk['link7'].copy();self.hand=o.qpos[HAND_IDX].copy();self.turn=self.end[:3,:3].copy();self.turn_set=False;self.held=None
   t=i-self.cfg['prefix'];p=self.end[:3,3]+np.array([0,0,(self.cfg['lift']+.04*v[7])*min(1.,t/40)]);h=self.hand.copy();h[[1,2,5,6,9,10,12,14]]+=v[5]*.15;rot=self.end[:3,:3].copy();phase='lift_and_hold'
   if 40<=t<55 and self.cfg['turn'] and not self.turn_set:
    current=held_direction(o);self.held=current
    if current['valid'] and self.target['valid']:
     aa=current['axis'];bb=self.target['axis'];bb=bb if aa@bb>=0 else -bb;cc=np.cross(aa,bb);ang=np.arctan2(np.linalg.norm(cc),aa@bb);cc/=max(np.linalg.norm(cc),1e-6);self.turn=R.from_rotvec(cc*ang).as_matrix()@rot;self.turn_set=True
   if t>=55 and self.cfg['turn']:
    rot=R.from_rotvec(R.from_matrix(self.turn@rot.T).as_rotvec()*min(1.,(t-55)/45)*(1.+.3*v[6])).as_matrix()@rot;phase='visual_turn'
   a=command(o,p,rot,h)
  return np.clip(a,-1,1),{'phase':phase,'goal':p,'hand_reference':h,'pen_valid':self.pen['valid'],'target_valid':self.target['valid'],'latent':self.z,'official_demo_prefix':self.cfg['prefix'],'turn_set':getattr(self,'turn_set',False),'held_measurement':getattr(self,'held',None)}
