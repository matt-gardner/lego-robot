"""Pure endpoint tests: signed normal distinguishes opposite faces; yaw does not alter level."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from level_contract import recorded_endpoint,footprint,declaration

class ContractTests(unittest.TestCase):
 def endpoint(self,euler,xy=(.2,.01),sg=1):
  q=Rotation.from_euler('xyz',euler,degrees=True).as_quat();p=np.r_[xy,.01,q[[3,0,1,2]]];z={'target':0,'goal':np.r_[.2,.01,0.],'bodies':np.array([[p]]),'phase':np.array(['rest']),'t':np.array([3.])};c={'target_index':0,'xy_goal_m':[.2,.01],'signed_up_axis':2,'signed_up_sign':sg};return recorded_endpoint(c,z)
 def test_yaw_and_metric(self):
  r=self.endpoint([0,0,85],(.203,.014));self.assertAlmostEqual(r['observed_xy_error_mm'],5);self.assertAlmostEqual(r['observed_face_error_deg'],0,places=5)
 def test_signed_face_and_tip(self):
  self.assertAlmostEqual(self.endpoint([180,0,0])['observed_face_error_deg'],180);self.assertAlmostEqual(self.endpoint([180,0,0],sg=-1)['observed_face_error_deg'],0);self.assertAlmostEqual(self.endpoint([35,0,0])['observed_face_error_deg'],35)
 def test_support_margin(self):
  v=np.array([[x,y,z] for x in [-.008,.008] for y in [-.004,.004] for z in [0,.003]]);self.assertTrue(footprint(v,[0,0,.001],2,1)['stable']);self.assertFalse(footprint(v,[.009,0,.001],2,1)['stable'])
if __name__=='__main__':unittest.main()
