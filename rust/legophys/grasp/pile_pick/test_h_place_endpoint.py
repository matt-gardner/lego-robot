import unittest
import numpy as np
from h_place_endpoint import assess

class Endpoint(unittest.TestCase):
    def setUp(self):
        self.rest=np.tile([0.,0.,0.,1.,0.,0.,0.],(31,1)); self.args=dict(rest_poses=self.rest,xy_error_mm=2.,height_mm=.01,face_deg=2.,opened=True,withdrawn=True,arm_links=[],table_contact=True)
    def ok(self,**change): return assess(**dict(self.args,**change))['passed']
    def test_outcome_not_opening_load_or_initial_lean(self):
        self.assertTrue(self.ok());self.assertTrue(self.ok(xy_error_mm=10.,face_deg=5.,height_mm=1.));self.rest[:,3:]=[0.,0.,0.,1.];self.assertTrue(self.ok())
    def test_real_failures(self):
        for kw in [dict(opened=False),dict(withdrawn=False),dict(table_contact=False),dict(arm_links=[4]),dict(xy_error_mm=11.),dict(height_mm=-2.),dict(face_deg=6.)]:
            with self.subTest(kw=kw):self.assertFalse(self.ok(**kw))
    def test_final_pose_alone_is_not_stability(self):
        self.rest[15,0]=.002;self.assertFalse(self.ok());self.rest[15,0]=0.; self.rest[15,3:]=[0.,0.,0.,1.];self.assertFalse(self.ok());self.rest[15,3:]=[-1.,0.,0.,0.];self.assertTrue(self.ok())
