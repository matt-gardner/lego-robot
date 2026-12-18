"""Read canonical accumulator totals passively at disjoint 50-tick boundaries. No new admission gates."""
import numpy as np
class Bins:
 def __init__(self):self.src=None;self.prev=None;self.rows=[]
 def tap(self,acc,phase,force=False):
  if self.src is None:self.src=acc
  if self.prev is None:self.prev=(0,0.,0.,0.,0.,np.zeros_like(acc.W_static),np.zeros_like(acc.W_proj))
  k=acc.ticks
  if k==self.prev[0] or (k%50 and not force):return
  a,b,c,d,e,st,pj=self.prev;ds=(acc.W_static-st)*1e6;dp=(acc.W_proj-pj)*1e6;i=int(ds.argmax());j=int(dp.argmax());de=(acc.dE-b)*1e6;arm=(acc.W_arm-c)*1e6;pairs=(acc.W_pairs-d)*1e6;static=(acc.W_static_sum-e)*1e6
  self.rows.append(dict(tick_start=a,tick_end=k,phase_end=str(phase),system_excess_uJ=de-arm,arm_work_uJ=arm,static_total_uJ=static,static_worst_part=i,static_worst_uJ=float(ds[i]),static_by_part_uJ=ds.tolist(),pair_total_uJ=pairs,projection_total_uJ=float(dp.sum()),projection_max_part=j,projection_max_uJ=float(dp[j])))
  self.prev=(k,acc.dE,acc.W_arm,acc.W_pairs,acc.W_static_sum,acc.W_static.copy(),acc.W_proj.copy())
