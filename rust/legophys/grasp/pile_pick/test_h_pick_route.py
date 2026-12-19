"""Zero-step regressions on actual pinned source piles. Does not launch collector, control or replay."""
import json,math
from pathlib import Path
import unittest
import numpy as np
import pile_pick as p
from push_try import load
from h_pick_clearance import select_base

DAY=Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218')

def route(row):
    m=json.loads((row/'manifest.json').read_text());_,poses,texts=load(m['pile']);t=m['target_index'];wp=p.world_points(poses,[p.shape_points(x) for x in texts]);a=(wp[t].max(0)+wp[t].min(0))[:2]/2;v=a-np.vstack(wp)[:,:2].mean(0);yaw=math.pi-math.atan2(v[1],v[0]);return select_base(poses,texts,t,a,yaw,.215,m['env']['ROBOT_FILE'],.3)

class TestRoute(unittest.TestCase):
    def test_matched_success(self):
        x=route(DAY/'H/H-009-1761-grasp'); self.assertTrue(x['found']);self.assertEqual(x['trials'][-1]['side_deg'],0)
    def test_move_around_obstruction(self):
        x=route(DAY/'H-continuous-001/H-c001-1950-grasp');self.assertFalse(x['trials'][0]['clear']);self.assertIn(68,x['trials'][0]['parts']);self.assertTrue(x['found']);self.assertTrue(x['trials'][-1]['clear'])
    def test_selector_uses_preflight_before_subprocess(self):
        import os,tempfile
        from unittest.mock import patch
        import shard_c_collect as c
        m=json.loads((DAY/'H-continuous-001/H-c001-1950-grasp/manifest.json').read_text());name='Hprep-place-test-1950'
        with tempfile.TemporaryDirectory() as tmp, patch.object(c,'OUT',Path(tmp)),patch.dict(os.environ,H_PLACE_ONLY='1'),patch.object(c,'calls',return_value=0) as call:
            c.one(0,0,1950,Path(m['pile']),m['accepted_record'],m['accepted_list_sha256'],'grasp',name,compact='upright');row=Path(tmp)/name;receipt=json.loads((row/'pickup_path_preflight.json').read_text());mm=json.loads((row/'manifest.json').read_text());self.assertEqual(call.call_count,1);self.assertEqual(mm['target_index'],receipt['candidates'][-1]['target']);self.assertTrue(receipt['candidates'][-1]['found']);self.assertIs(mm['quota_credit'],False)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='--report':
        for path in sys.argv[2:]:
            x=route(Path(path));print(Path(path).name,'clear route',x['found'],'headings checked',len(x['trials']),'last',x['trials'][-1],flush=True)
    else:unittest.main()
