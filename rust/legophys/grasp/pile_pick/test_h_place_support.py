"""No physics. Controls from immutable saved recordings; counterfactual channel substitutions are explicit."""
import hashlib,json,unittest
from pathlib import Path
import numpy as np
from h_place_support import assess,target_static_vertical_ns

ROOT=Path('/mnt/dockyard/lego-robot-data/outputs');CASE=ROOT/'h-route-repair-validation-v1/original-goal-place-v1';SEALED=ROOT/'day-20261218/H'

def load(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Support(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r=load(CASE/'result.json');s=load(CASE/'support.json');assert digest(CASE/'result.json')=='e0dc107ab4604a94458fc6cf28b2fdbcf7d8ab563b717f93bc08b9cb58f8cd7b';assert digest(CASE/'support.json')=='44fcc3f9b4e5cf138948021ca26497482dbe491cbd5bf3406cc3720f95ea816f' and digest(CASE/'continuation.npz')==r['continuation_sha256'];assert not r['endpoint']['passed'] and r['quota_credit'] is False
        with np.load(CASE/'continuation.npz') as z:
            poses=z['suffix_bodies'][:,34];ph=z['suffix_phase'];cls.carry=poses[ph=='transport'];cls.base=dict(rest_poses=poses[ph=='rest'],xy_error_mm=r['xy_error_mm'],height_mm=r['height_mm'],face_deg=r['face_tilt_deg'],opened=r['endpoint']['gates']['opened'],withdrawn=r['endpoint']['gates']['withdrawn'],arm_links=r['endpoint']['terminal_arm_links'],table_contact=r['endpoint']['gates']['table_contact'],expected_ticks=int(sum(z['suffix_tick_phase']=='rest')),rest_static_ns=[x.get('static',0.) for x in s['rest_tick_signed_vertical_impulses_Ns']]);assert len(cls.carry)>2
    def verdict(self,**changes):return assess(**dict(self.base,**changes))
    def test_1950_false_negative(self):
        v=self.verdict();self.assertTrue(v['passed']);self.assertFalse(v['terminal_table_overlap']);self.assertAlmostEqual(v['rest_static_upward_net_Ns'],.014166137071728037)
    def test_sealed_off_goal_despite_supported_rest(self):
        d=SEALED/'H-held009-1767-place';r=load(d/'suffix_result.json');n=load(d/'native_diagnostics.json');self.assertEqual(digest(d/'episode.npz'),n['recording_sha256']);trace=[x.get('static',0.) for x in n['terminal_rest_vertical_impulses_by_partner_kind_Ns']];err=1000*np.linalg.norm(np.array(r['terminal_xy_m'])-r['goal_xy_m']);v=self.verdict(xy_error_mm=err,rest_static_ns=trace);self.assertTrue(v['gates']['signed_static_rest_support']);self.assertFalse(v['gates']['at_declared_xy']);self.assertFalse(v['passed'])
    def test_unreleased_and_unsupported_channels(self):
        n=load(SEALED/'H-009-1761-grasp/native_diagnostics.json');links=n['terminal']['jaw_links'];trace=[x.get('static',0.) for x in n['terminal_rest_vertical_impulses_by_partner_kind_Ns']];self.assertEqual(links,[4,5]);self.assertEqual(sum(trace),0);self.assertFalse(self.verdict(opened=False,withdrawn=False,arm_links=links)['passed']);self.assertFalse(self.verdict(table_contact=True,rest_static_ns=trace,expected_ticks=len(trace))['passed'])
    def test_moving_despite_other_passing_channels(self):self.assertFalse(self.verdict(rest_poses=self.carry)['gates']['settled']);self.assertFalse(self.verdict(rest_poses=self.carry)['passed'])
    def test_missing_incomplete_invalid_or_negative_support(self):
        for trace in (None,[],self.base['rest_static_ns'][:-1],[float('nan')]*500,[-1.]*500):self.assertFalse(self.verdict(rest_static_ns=trace,table_contact=True)['passed'])
    def test_signed_endpoints(self):
        t={'kind':'pile','body_id':35};o={'kind':'pile','body_id':7};st={'kind':'static'};arm={'kind':'arm'};row=lambda a,b,j:{'a':a,'b':b,'impulse_on_b_world_ns':[0,0,j]};self.assertEqual(target_static_vertical_ns([row(t,st,-3),row(st,t,2),row(arm,t,90),row(st,o,20),row(t,o,7)],35),5)
