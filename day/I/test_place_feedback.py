import unittest
import numpy as np
from types import SimpleNamespace
from place_feedback import safe_to_open,static_load,center_over_goal,seat,PlaceAbort
class Fixture:
 dt=.002
 def __init__(self):self.z=.0016;self.x=.003;self.time=0.;self.gripped=True;self.force=0.;self.q=np.zeros(6);self.cmd=self.q.copy();self.opened=False
 def joints(self):return self.q
 def poses(self):return [[self.x,0,self.z,1,0,0,0]]
 def velocities(self):return [[0]*6]
 def body_mass_properties(self):return [{'mass_kg':1/9.81}]
 def current_arm_contacts(self):return [(4,1,0)] if self.gripped else []
 def impulse_ledger(self):return {'last_native_interval':{'pairs':[{'a':{'kind':'static'},'b':{'kind':'pile','body_id':1},'impulse_on_b_world_ns':[0,0,self.force*self.dt]}]}}
 def site_pose(self,*_):return [self.x,0,self.z]
 def hold(self,n):self.time+=n*self.dt
 def move(self,q,n,stop=None):self.cmd=q.copy();self.q=q.copy();self.x=q[0];self.z=max(0,q[2]);self.force=1. if q[2]<=0 else 0.;self.hold(n);return n if stop and stop(self) else None
 def ik(self,xyz,*_):return np.r_[xyz,0,0],0
class Tests(unittest.TestCase):
 def test_no_air_release(self):
  self.assertFalse(safe_to_open(.004,.00159,0,0));self.assertFalse(safe_to_open(.027,0,1,0));self.assertFalse(safe_to_open(0,0,4,0));self.assertTrue(safe_to_open(.003,.000001,1,0))
 def test_part_correction_and_load_transfer(self):
  f=Fixture();r={};center_over_goal(f,f,f,0,0,f.ik,np.zeros(2),-.17,r);self.assertLess(abs(f.x),.002);seat(f,f,f,0,np.zeros((1,3)),0,f.ik,np.zeros(2),0,lambda _:np.eye(3),-.17,r);self.assertTrue(r['verified_load_before_open']);self.assertEqual(static_load(f,0),1.)
 def test_overload_unloads_before_opening(self):
  f=Fixture();f.z=0;f.x=0;f.force=12.52;r={}
  # The load drops into the release window only after upward relief.
  def relieve(q,n,stop=None):
   self.assertGreater(q[2],0);f.force=1.;f.cmd=q.copy();f.hold(n)
  f.move=relieve;seat(f,f,f,0,np.zeros((1,3)),0,f.ik,np.zeros(2),0,lambda _:np.eye(3),-.17,r);self.assertEqual(r['pre_open_measured']['static_weight_fractions'],[1.]*10)
 def test_empty_hand_is_not_placed(self):
  f=Fixture();f.gripped=False
  with self.assertRaisesRegex(PlaceAbort,'not_held'):center_over_goal(f,f,f,0,0,f.ik,np.zeros(2),-.17,{})
if __name__=='__main__':unittest.main()
