"""Frozen L2 inference; has no training/reward imports."""
import argparse,json,hashlib,torch,time
from pathlib import Path
import numpy as np
import imageio.v2 as iio
from .env import Env
from .policy import Actor,Program as LegacyProgram

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--program',choices=['legacy','demo']);p.add_argument('--seed',type=int,default=21);p.add_argument('--out',default='l2_replay');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 start=time.monotonic();meta=torch.load(a.checkpoint,map_location='cpu',weights_only=True);kind=a.program or ('demo' if meta.get('program')=='l2_demo_visual_turn_v3_online' else 'legacy')
 if kind=='demo':
  from . import demo_program
  demo_program.CONFIG['turn']=True;Program=demo_program.Program
  if 'grasp_asset_sha256' in meta:assert hashlib.sha256(Path(demo_program.CONFIG['demo_path']).read_bytes()).hexdigest()==meta['grasp_asset_sha256']
 else:Program=LegacyProgram
 model=Actor.load(a.checkpoint);e=Env();o=e.reset(a.seed);program=Program(model,e.fk);actions=[];props=[];events=[e.event.copy()];writers={k:iio.get_writer(str(out/(k+'.mp4')),fps=20,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-threads','1']) for k in o.rgb}
 try:
  for step in range(301):
   props.append(np.r_[o.qpos,o.qvel])
   for k,im in o.rgb.items():writers[k].append_data(im)
   if step==300 or (step and (e.event['terminated'] or e.event['truncated'])):break
   act,_=program.act(o);actions.append(act);o,done=e.step(act);events.append(e.event.copy())
 finally:
  for w in writers.values():w.close()
  e.close()
 np.savez_compressed(out/'trajectory.npz',actions=actions,proprio=props)
 result={'task':'ReorientPen-v1','program':kind,'seed':a.seed,'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),'steps':len(actions),'official_success':any(x['success'] for x in events),'reset_success':events[0]['success'],'events':events,'constructor_reset_attempts':1,'explicit_resets':e.resets,'reset_physics_steps':e.reset_steps,'wall_s':time.monotonic()-start,'scope':'official RGB/proprio inference; official success does not independently establish grasp'}
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='events'}))
if __name__=='__main__':main()
