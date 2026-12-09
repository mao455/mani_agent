"""RGB and qpos/qvel firewall. FK is computed from the public URDF."""
from dataclasses import dataclass
from contextlib import redirect_stdout
import io
import numpy as np
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET
CAMERAS=('front_camera','left_camera','top_camera','robot_camera')
INSTRUCTION='Reorient the pen in-hand to match the displayed target pen orientation.'
def array(x):return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
@dataclass
class Observation:
 rgb:dict
 qpos:np.ndarray
 qvel:np.ndarray
 fk:dict
 step:int
 instruction:str=INSTRUCTION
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
class Env:
 def __init__(self):
  import genesis as gs
  from maniladder.rl.il_config import init_genesis,il_env_kwargs
  if not gs._initialized:init_genesis(0)
  import gymnasium as gym,maniladder.envs
  with redirect_stdout(io.StringIO()):self.env=gym.make('ReorientPen-v1',**il_env_kwargs(obs_mode='rgb',env_id='ReorientPen-v1',reward_mode='none'))
  self.steps=0;self.resets=0;self.reset_steps=0;self.t=0
  agent=self.env.unwrapped.agent
  joints=sorted([j for j in agent.robot.joints if j.n_dofs==1],key=lambda j:j.dofs_idx_local[0])
  self.names=[j.name for j in joints];self.fk=FK(agent.urdf_path,self.names)
  self.metadata={'task':'ReorientPen-v1','horizon':300,'action_shape':list(self.env.action_space.shape),'joint_names':self.names,'control_hz':self.env.unwrapped.control_freq,'sim_hz':self.env.unwrapped.sim_freq,'policy_fields':['instruction','sensor_data.*.rgb','agent.qpos','agent.qvel','URDF FK','causal action/observation history']}
  self.event={}
 def observation(self,raw):
  q=array(raw['agent']['qpos']).reshape(-1).copy()
  return Observation({k:array(raw['sensor_data'][k]['rgb']).squeeze().astype(np.uint8).copy() for k in CAMERAS},q,array(raw['agent']['qvel']).reshape(-1).copy(),self.fk(q),self.t)
 def reset(self,seed):
  scene=self.env.unwrapped.scene;old=scene.step
  def counted(*a,**kw):self.reset_steps+=1;return old(*a,**kw)
  scene.step=counted
  try:
   with redirect_stdout(io.StringIO()):raw,info=self.env.reset(seed=seed)
  finally:scene.step=old
  self.t=0;self.resets+=1;self.event={'success':bool(array(info.get('success',False)).any()),'terminated':False,'truncated':False,'step':0}
  return self.observation(raw)
 def step(self,a):
  a=np.asarray(a,dtype=np.float32);assert a.shape==(22,) and np.isfinite(a).all()
  with redirect_stdout(io.StringIO()):raw,discard_reward,terminated,truncated,info=self.env.step(np.clip(a,-1,1))
  self.steps+=1;self.t+=1
  self.event={'success':bool(array(info.get('success',False)).any()),'terminated':bool(array(terminated).any()),'truncated':bool(array(truncated).any()),'step':self.t}
  return self.observation(raw),self.event['terminated'] or self.event['truncated']
 def close(self):self.env.close()
