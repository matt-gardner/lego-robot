"""Passive readback of native endpoint contacts, final rest loading and component windows."""
import numpy as np

def endpoint(w,T):
 return dict(jaw_links=sorted({int(a) for a,b,*_ in w.current_arm_contacts() if b==T+1 and a in (4,5)}),other_part_or_static_contacts=[[int(a),int(b),float(g)] for a,b,g in w.current_contacts() if T+1 in (a,b)])

class Native:
 def __init__(self,phase,target):
  self.T=target;self.last=len(phase);self.start=self.last
  while self.start and phase[self.start-1]=='rest':self.start-=1
  self.support=[];self.components=[];self.old=None
 def observe(self,w,acc):
  i=acc.ticks
  if i%50==0 or i==self.last:
   # Read cumulative terms only; integrator unchanged.
   current=np.r_[acc.dE,acc.W_arm,acc.W_pairs,acc.W_static_sum,acc.W_proj.sum(),acc.W_grav,acc.W_static,acc.W_proj];delta=(current-(0 if self.old is None else self.old))*1e6;self.components.append(delta.tolist());self.old=current
  if i<=self.start:return
  imp={}
  for pair in w.impulse_ledger()['last_native_interval']['pairs']:
   for end,other,sgn in [('a','b',-1),('b','a',1)]:
    p=pair[end]
    if p['kind']=='pile' and p['body_id']==self.T+1:
     k=pair[other]['kind'];imp[k]=imp.get(k,0.)+sgn*pair['impulse_on_b_world_ns'][2]
  self.support.append(imp)
 def report(self,w,acc):
  mg=acc.M[self.T]*9.81;v=np.array([p.get('static',0.) for p in self.support]);return dict(terminal=endpoint(w,self.T),dt_s=w.dt,terminal_rest_start_tick=self.start,terminal_rest_end_exclusive=self.last,terminal_rest_vertical_impulses_by_partner_kind_Ns=self.support,target_weight_N=mg,mean_upward_static_weight_fraction=float(v.mean()/(mg*w.dt)) if len(v) else None,component_windows_columns=['dE','W_arm','W_part_part','W_static','W_proj','W_gravity','W_static[part 0..n-1]','W_proj[part 0..n-1]'],component_windows_uJ=self.components,n_parts=len(acc.M),component_window_ticks=50,note='Separate diagnostics read passively from unchanged accumulator. Last partial window ends on terminal tick.')
