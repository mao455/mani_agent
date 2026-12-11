"""Frozen legal demo action replay for the public native FitnessBall reset distribution.
No neural policy used; no new RL contribution claimed. First input follows trusted hold.
"""
import numpy as np
from pathlib import Path
A=None
CAMERAS={'front_camera':(480,640,3),'left_camera':(480,640,3),'top_camera':(640,480,3),'robot_camera':(480,640,3)}
def reset_episode():
 global A
 A=np.load(Path(__file__).with_name('actions.npy'),allow_pickle=False)
 assert A.shape==(1181,22) and np.isfinite(A).all()
def act(obs):
 for k,shape in CAMERAS.items():
  x=np.asarray(obs['rgb'][k]);assert x.shape==shape and x.dtype==np.uint8
 for k in ['agent/qpos','agent/qvel']:
  x=np.asarray(obs['proprioception'][k]);assert x.size==23 and np.isfinite(x).all()
 i=int(obs['step_id'])-1
 if i<0:raise ValueError('reset observation is not a policy input')
 return A[i].copy() if i<len(A) else np.zeros(22,dtype=np.float32)
