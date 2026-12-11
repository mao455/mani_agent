"""Public native runner. Scores remain outside the frozen policy input."""
import argparse,contextlib,hashlib,io,json,pathlib,time
import numpy as np
from . import controller
CAMERAS=tuple(controller.CAMERAS)
def ar(x):return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
def obs(raw,step):
 return {'rgb':{k:ar(raw['sensor_data'][k]['rgb']).copy() for k in CAMERAS},'proprioception':{'agent/'+k:ar(raw['agent'][k]).copy() for k in ('qpos','qvel')},'step_id':step}
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--out',required=True);p.add_argument('--xy-range',type=float,choices=[0.,.005,.01],default=0.);a=p.parse_args()
 out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
 import genesis as gs,gymnasium as gym,imageio.v2 as iio
 from maniladder.rl.il_config import init_genesis,il_env_kwargs
 init_genesis(0)
 import maniladder.envs
 kw=il_env_kwargs(obs_mode='rgb',env_id='TweezersPickPlace-v1',reward_mode='none')
 if a.xy_range:
  rr=((-a.xy_range,a.xy_range),(-a.xy_range,a.xy_range),(0.,0.));kw.update(tweezers_pos_offset_range=rr,cube_pos_offset_range=rr)
 start=time.monotonic();env=None;writers={};actions=[];proprio=[];events=[];steps=0;result={'task':'TweezersPickPlace-v1','seed':a.seed,'xy_range_m':a.xy_range,'native_success':False,'status':'initializing','input':'four RGB and qpos/qvel; first after trusted zero hold','source':'authorized demo replay + initialRGB alignment +publicFK tracking + frozen residual weights','training_updates_in_source_run':3}
 def record(raw,event):
  events.append(event);proprio.append(np.r_[ar(raw['agent']['qpos']).reshape(-1),ar(raw['agent']['qvel']).reshape(-1)])
  for k in CAMERAS:writers[k].append_data(ar(raw['sensor_data'][k]['rgb']).astype(np.uint8))
 try:
  with contextlib.redirect_stdout(io.StringIO()):env=gym.make('TweezersPickPlace-v1',**kw);raw,info=env.reset(seed=a.seed)
  assert env.action_space.shape==(22,) and env.get_wrapper_attr('_max_episode_steps')==600
  writers={k:iio.get_writer(str(out/(k+'.mp4')),fps=20,codec='libx264',quality=7,macro_block_size=1,ffmpeg_params=['-threads','1']) for k in CAMERAS}
  record(raw,{'step':0,'success':bool(ar(info.get('success',False)).any()),'terminated':False,'truncated':False})
  controller.reset_episode()
  while steps<600:
   action=np.zeros(22,dtype=np.float32) if steps==0 else controller.act(obs(raw,steps))
   action=np.asarray(action,dtype=np.float32)
   if action.shape!=(22,) or not np.isfinite(action).all():raise ValueError('invalid action')
   with contextlib.redirect_stdout(io.StringIO()):raw,reward,term,trunc,info=env.step(action)
   steps+=1;actions.append(action.copy());event={'step':steps,'success':bool(ar(info.get('success',False)).any()),'terminated':bool(ar(term).any()),'truncated':bool(ar(trunc).any())};record(raw,event);result['native_success']|=event['success']
   if event['terminated'] or event['truncated']:break
  result.update(status='complete',termination_reason='native_terminated' if event['terminated'] else 'native_truncated' if event['truncated'] else 'native_horizon')
 except Exception as e:result.update(status='error',error=str(e));raise
 finally:
  for w in writers.values():w.close()
  if env:env.close()
  result.update(control_steps=steps,wall_s=time.monotonic()-start,actions_sha256=hashlib.sha256(pathlib.Path(controller.__file__).with_name('actions.npy').read_bytes()).hexdigest())
  np.savez_compressed(out/'trajectory.npz',actions=np.asarray(actions),proprio=np.asarray(proprio));(out/'native_events.json').write_text(json.dumps(events));(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
