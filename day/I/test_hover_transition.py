import unittest
from types import SimpleNamespace
import numpy as np
from hover_transition import bridge_plan

class Fixture:
    w = None
    robot = SimpleNamespace(site_pose=lambda w,name,q: [*q[:3],1,0,0,0])
    face = (2,1)
    rot = staticmethod(lambda quat: np.eye(3))
    def solve(self,site,normal,seed,body_offset):
        return np.r_[site-body_offset, 0., 0.], 0.

class Tests(unittest.TestCase):
    def plan(self,others=(),z=.05):
        return bridge_plan(Fixture(),np.array([.2,0,z,0,0,-.17]),np.array([.205,0,z,1,0,0,0]),np.array([.210,0]),np.zeros((1,3)),0.,others)
    def test_body_not_site_is_target(self):
        q,probes=self.plan(); self.assertAlmostEqual(q[0],.205); self.assertAlmostEqual(probes[-1]['target_xyz_m'][0],.210)
    def test_obstacle_blocks_entire_segment(self):
        q,probes=self.plan([np.array([[.200,-.01,-.02],[.220,.01,.10]])]); self.assertIsNone(q); self.assertTrue(all(x['reject']=='neighbor_bounds' for x in probes))
    def test_low_start_has_no_hover_bridge(self):
        q,probes=self.plan(z=.008); self.assertIsNone(q); self.assertTrue(all(x['reject']=='hover_corridor' for x in probes))
if __name__=='__main__': unittest.main()
