import unittest
import numpy as np
from surface_trial import eligible,position_for_open
from place_feedback import PlaceAbort
from level_contract import ordinary_grade

class SurfaceTests(unittest.TestCase):
 def sample(self,**kw):return dict(xy_error_mm=.7,gap_mm=.005,speed_m_s=.001,signed_face_from_vertical_deg=1.,named_jaws=[4],other_piece_contact=False,static_weight_fraction=0.)|kw
 def test_release_not_support(self):
  for load in (0.,.24,.65,1.3):self.assertTrue(eligible(self.sample(static_weight_fraction=load)))
  self.assertFalse(eligible(self.sample(named_jaws=[])));self.assertTrue(eligible(self.sample(other_piece_contact=True)));self.assertFalse(eligible(self.sample(xy_error_mm=11)));self.assertFalse(eligible(self.sample(gap_mm=12)))
 def test_position_not_grade(self):
  class F:
   def site_pose(self,*_):return [0,0,0]
   def joints(self):return [0]*6
  f=F();r={};position_for_open(f,f,None,0,None,np.zeros(2),0,-.17,self.sample,r);self.assertEqual(r['pre_open_measured']['static_weight_fraction'],0);self.assertNotIn('verified_load_before_open',r)
  for release,clear,withdraw in [(False,True,True),(True,False,True),(True,True,False)]:self.assertFalse(ordinary_grade(xy=0,face=0,height=0,speed=0,preopen=release,cleared=clear,withdrawn=withdraw,rest_path=0,rest_rot=0,abort=None))
 def test_signed_window_without_fixed_force_share(self):
  from surface_grade import supported_at_rest
  def verdict(vals):return supported_at_rest({'rows':[dict(tick=i+1,phase='rest',vertical_impulses_Ns={'static':v}) for i,v in enumerate(vals)]},1,len(vals))['present']
  self.assertTrue(verdict([.001,0,.002,0,.01,0]));self.assertFalse(verdict([.01,0,0,0]));self.assertFalse(verdict([0,0,0,0]))
 def test_no_empty_hand(self):
  class F:
   def site_pose(self,*_):return [0,0,0]
   def joints(self):return [0]*6
  with self.assertRaisesRegex(PlaceAbort,'lost_part'):position_for_open(F(),F(),None,0,None,np.zeros(2),0,-.17,lambda:self.sample(named_jaws=[]),{})
