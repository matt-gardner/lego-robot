"""Passive, single-recording force-path diagnostic. No step/control, no behavioral predicate."""
import numpy as np

RECORDING = 'c8c6e38fadbd6c76fda1528543516d598dcf2538fcd08386e461945ada3d8a1a'

class Transmission:
    def __init__(self,target): self.target=target; self.rows=[]
    def observe(self,tick,pairs):
        summed={}
        for p in pairs:
            for side,other,sgn in [('a','b',-1),('b','a',1)]:
                x,y=p[side],p[other]
                if x['kind']!='pile':continue
                idx=x['body_id']-1
                if y['kind']=='arm': key=(0,idx)
                elif idx==self.target and y['kind']=='pile': key=(1,y['body_id']-1)
                else:continue
                v=sgn*np.asarray(p['impulse_on_b_world_ns'],float); summed[key]=summed.get(key,0.)+v
        for (edge,part),v in summed.items():
            if np.any(v):self.rows.append((tick,edge,part,*v))
    def save(self,path,exact):
        with path.open('xb') as f:
            np.savez_compressed(f,recording_sha256=RECORDING,bit_exact=exact,target_index=self.target,columns=['tick_1based','edge_0_arm_on_part_1_part_on_target','part_index_0based','Jx_Ns','Jy_Ns','Jz_Ns'],rows=np.asarray(self.rows,dtype=float).reshape(-1,6))
