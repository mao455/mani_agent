"""Official RGB observation firewall. No task-state adapter imports."""
from contextlib import redirect_stdout
from dataclasses import dataclass
import io,random
import numpy as np
import torch
CAMERAS=('front_camera','left_camera','top_camera','robot_camera')
INSTRUCTION='Use the tweezers to pick up the cube and place it on the red target.'
def array(x):
 return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
@dataclass(frozen=True)
class Input:
 instruction:str
 rgb:dict
 qpos:np.ndarray
 qvel:np.ndarray
 tcp_pos:np.ndarray
 tcp_quat:np.ndarray
 hand:np.ndarray
 time:float

def filter_observation(raw,robot_fk,t):
 rgb={k:array(raw['sensor_data'][k]['rgb']).squeeze().astype(np.uint8).copy() for k in CAMERAS}
 for k,x in rgb.items():
  if x.ndim!=3 or x.shape[-1]!=3:raise ValueError((k,x.shape))
 qpos=array(raw['agent']['qpos']).reshape(-1).copy();qvel=array(raw['agent']['qvel']).reshape(-1).copy()
 return Input(INSTRUCTION,rgb,qpos,qvel,np.array(robot_fk[0]),np.array(robot_fk[1]),qpos[-16:].copy(),t)

class RGBEnv:
 def __init__(self,seed=0):
  import genesis as gs
  from maniladder.rl.il_config import init_genesis,il_env_kwargs
  if not gs._initialized:init_genesis(seed)
  import gymnasium as gym,maniladder.envs
  self._env=gym.make('TweezersPickPlace-v1',**il_env_kwargs(obs_mode='rgb',cameras=CAMERAS,env_id='TweezersPickPlace-v1',reward_mode='none'))
  self.steps=0;self.reset_calls=0;self.reset_physics_steps=0;self.t=0;self.horizon=600
  self.scales=np.array([.1]*3+[-.5]*3+[.1]*16)
  self.__official_success=False
 def _input(self,raw):
  tcp=self._env.unwrapped.agent.tcp
  return filter_observation(raw,(array(tcp.get_pos()),array(tcp.get_quat())),self.t*.05)
 def reset(self,seed=0):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  scene=self._env.unwrapped.scene;step=scene.step
  def counted(*a,**k):self.reset_physics_steps+=1;return step(*a,**k)
  scene.step=counted
  try:
   with redirect_stdout(io.StringIO()):raw,_=self._env.reset(seed=seed)
  finally:scene.step=step
  self.reset_calls+=1;self.t=0;self.__official_success=False
  return self._input(raw)
 def step(self,action):
  a=np.asarray(action,dtype=np.float32).copy()
  if a.shape!=(22,) or not np.isfinite(a).all():raise ValueError('invalid action')
  a=np.clip(a,-1,1);a[3:6]/=max(1.,np.linalg.norm(a[3:6]))
  with redirect_stdout(io.StringIO()):raw,_discard_reward,_discard_terminated,truncated,info=self._env.step(a)
  self.steps+=1;self.t+=1
  # Evaluator-only latch, never returned to learner/policy. Train always uses fixed horizon.
  self.__official_success |= bool(array(info.get('success',False)).any())
  return self._input(raw),self.t>=self.horizon
 def evaluation_success(self):return self.__official_success
 def close(self):self._env.close()
