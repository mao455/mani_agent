"""Demo replay with object-relative initial RGB alignment. No truth or seed input."""
import numpy as np,json
from pathlib import Path
from .vision import measurement
from .public_fk import FK
A=None;offsets=None;last=None
P=Path(__file__).parent
CAMERAS={'front_camera':(480,640,3),'left_camera':(480,640,3),'top_camera':(640,480,3),'robot_camera':(480,640,3)}
def reset_episode():
 global A,offsets,last,refs,fk,tcp_ref,latent,rlshape,W
 latent=None;rlshape=None;W=np.load(P/'weights.npy')
 fk=FK(P/'robot.urdf',json.loads((P/'dof_names.json').read_text()));tcp_ref=np.load(P/'reference_robot.npz')['tcp']
 A=np.load(P/'actions.npy');refs=json.loads((P/'reference.json').read_text());offsets=None;last=np.zeros(2)
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*(3-2*x)
def act(obs):
 global offsets,last,latent,rlshape
 for k,shape in CAMERAS.items():assert np.asarray(obs['rgb'][k]).shape==shape
 i=int(obs['step_id'])-1
 if offsets is None:
  offsets={}
  for k in ['tool','cube']:
   m=measurement(np.asarray(obs['rgb']['top_camera']),k)
   if m is None:offsets[k]=np.zeros(2);continue
   du=m['uv']-refs[k]['uv'];f=320/np.tan(np.deg2rad(15))
   offsets[k]=np.clip(du*np.array([1.,-1.])*(3-refs[k]['z_from_rgb'])/f,-.025,.025)
  print('initial_rgb_offsets', {k:v.tolist() for k,v in offsets.items()},flush=True)
 if latent is None:
  x=np.r_[offsets['tool']/.01,offsets['cube']/.01,1.]
  mu=W@x;latent=mu
  rlshape=np.tanh(latent)*np.array([.004,.004,.003,.25])
  print('RL_SAMPLE '+json.dumps({'features':x.tolist(),'mean':mu.tolist(),'latent':np.asarray(latent).tolist(),'physical_residual':rlshape.tolist()}),flush=True)
 tool=offsets['tool'];cube=offsets['cube']
 if i<170:target=tool*smooth(i/45.)
 elif i<230:target=tool+(cube-tool)*smooth((i-170)/60.)
 elif i<340:target=cube
 else:target=cube*(1-smooth((i-340)/80.))
 action=A[i].copy() if i<len(A) else np.zeros(22,dtype=np.float32)
 action[:2]+=(target-last)/.1;last=target
 q=np.asarray(obs['proprioception']['agent/qpos']).reshape(-1);current=fk(q)['link7'][:3,3]
 goal=tcp_ref[min(i+1,len(tcp_ref)-1)].copy();goal[:2]+=target
 phase=smooth((i-180)/50.)*(1-smooth((i-340)/70.));goal+=rlshape[:3]*phase
 action[6:]*=np.exp(rlshape[3]*phase)
 correction=np.clip(.35*(goal-current)/.1,-.10,.10);action[:3]+=correction
 if i%40==0:print('tracking_error',i,(goal-current).tolist(),flush=True)
 return action
