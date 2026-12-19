"""Synthetic unit checks only; isolated tempfile, never part of H collection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from day_h_idle import annotate
from shard_c_collect import sha,save

def check(root,name,phase='approach',motion=False):
 row=root/name;row.mkdir();ticks=np.arange(0,601,20);n=int(ticks[-1]);z=np.zeros((n,6));b=np.zeros((len(ticks),2,7));b[:,:,3]=1
 if motion:b[:,1,0]=np.linspace(0,.001,len(ticks))
 np.savez(row/'episode.npz',tick_phase=np.full(n,phase),cmd=z,bodies=b,t=ticks*.002);np.savez(row/'episode.proprio.npz',obs_to_tick=ticks,joint_q_rad=np.zeros((n+1,6)),joint_qdot_rad_s=np.zeros((n+1,6)));np.savez(row/'episode.applied.npz',applied_joint_setpoints_rad=z);h=sha(row/'episode.npz');save(row/'manifest.json',{'recording_sha256':h});save(row/'episode.verify.json',{'bit_exact_all':True,'sha256':h});result=annotate(row,root=root);assert sha(row/'episode.npz')==h;return result['intervals_native_tick_half_open']
if __name__=='__main__':
 with TemporaryDirectory() as td:
  root=Path(td);assert check(root,'quiet')==[[60,540]];assert check(root,'slow_glide',motion=True)==[]
  for p in ('view','hold','rest','place','release','lift','close','settle'):assert check(root,'proof_'+p,p)==[]
 print('Known quiet positive, slow-glide negative and 8 proof-phase negatives passed; originals unchanged.')
