"""Execute a frozen skill; no optimizer, reward or training imports."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
from .env import RGBEnv
from .policy import Actor,Program

def main():
 p=argparse.ArgumentParser(description='Run the frozen RGB Tweezers agent on official ManiLadder')
 p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=600);p.add_argument('--video',type=Path)
 a=p.parse_args()
 artifact=Path(__file__).resolve().parents[1]/'artifact.json'
 if artifact.exists():
  for name,digest in json.loads(artifact.read_text())['files'].items():
   if hashlib.sha256((artifact.parent/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen artifact mismatch: '+name)
 actor=Actor.load(a.checkpoint);program=Program(actor);e=RGBEnv(a.seed);start=time.monotonic();writer=None
 if a.video:
  import imageio.v2 as iio
  a.video.parent.mkdir(parents=True,exist_ok=True);writer=iio.get_writer(str(a.video),fps=10,codec='libx264')
 try:
  o=e.reset(a.seed)
  for i in range(min(a.steps,600)):
   if writer and i%2==0:writer.append_data(o.rgb['front_camera'])
   action,diagnostics=program.act(o);o,done=e.step(action)
   if done:break
  print(json.dumps({'steps':e.steps,'official_success':e.evaluation_success(),'last_phase':program.phase,'wall_s':time.monotonic()-start,'note':'official success alone does not establish tweezer-tip cube transport'}))
 finally:
  if writer:writer.close()
  e.close()
if __name__=='__main__':main()
