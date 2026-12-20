import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick'))
from prebind_place import choose,rank,RULE
from place_conversion import report
class PrebindTests(unittest.TestCase):
 def test_no_outcome_input_and_no_ineligible_target(self):
  import dense_tilt as dt,pile_pick as p
  text=json.dumps(dict(shapes=[dict(kind='box',pose=dict(xyz=[0,0,0],quat=[1,0,0,0]),half_extents_m=[.008,.004,.006]) ]));P=np.array([[0,0,.03,1,0,0,0],[.15,.1,.03,1,0,0,0],[.15,.102,.03,1,0,0,0]]);wp=p.world_points(P,[p.shape_points(text)]*3);choices=[(20,1),(1,0)]
  self.assertEqual(rank(wp,choices)[0]['target'],0);t,e,r=choose(P,[text]*3,wp,choices);self.assertEqual(t,0);self.assertNotIn(2,[x['target'] for x in r['eligible_candidates']]);self.assertEqual(e['I_SETTLED_SWEEP_HEADING'],'1');self.assertTrue(r['trials'][-1]['headings'][-1]['clear']);self.assertEqual(dt._robot()[0].time,0.)
  t,_,r=choose(P,[text]*3,wp,choices,seconds=0);self.assertIsNone(t);self.assertEqual(r['trials'][-1]['outcome'],'planning_budget_expired')
 def test_wide_vertical_grasp_rejected_before_clear_route_can_bind(self):
  import pile_pick as p
  text=json.dumps(dict(shapes=[dict(kind='box',pose=dict(xyz=[0,0,0],quat=[1,0,0,0]),half_extents_m=[.024,.024,.005])]));P=np.array([[0,0,.03,1,0,0,0],[.15,.1,.03,1,0,0,0]]);wp=p.world_points(P,[p.shape_points(text)]*2);t,_,r=choose(P,[text]*2,wp,[(1,0)]);self.assertIsNone(t);checks=[h for v in r['trials'] for h in v['headings']];self.assertTrue(checks);self.assertTrue(all(h['phase']=='width' and h['width_mm']>h['limit_mm'] for h in checks))
 def test_skip_wide_body_then_bind_narrow_alternative(self):
  import pile_pick as p
  def box(h):return json.dumps(dict(shapes=[dict(kind='box',pose=dict(xyz=[0,0,0],quat=[1,0,0,0]),half_extents_m=h)]))
  texts=[box([.024,.024,.005]),box([.008,.004,.006])];P=np.array([[0,0,.03,1,0,0,0],[.15,.10,.03,1,0,0,0]]);wp=p.world_points(P,[p.shape_points(x) for x in texts]);t,_,r=choose(P,texts,wp,[(20,0),(1,1)]);self.assertEqual(t,1);self.assertEqual(r['trials'][0]['target'],0);self.assertTrue(all(h['phase']=='width' and h['width_mm']>18. for h in r['trials'][0]['headings']));accepted=r['trials'][-1]['headings'][-1];self.assertTrue(accepted['clear'] and accepted['within_width']);self.assertLessEqual(accepted['width_mm'],accepted['limit_mm'])
 def test_unbound_intent_is_counted_even_before_binding(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);(root/'progress.json').write_text('{"attempt_manifests":[]}');s=root/'checkpoints/prebind-v1/test';s.mkdir(parents=True);reg=dict(selection_policy=RULE,selection_id='test',seed=1,target=None,started='2027',collection_intent='place');(s/'intent.json').write_text(json.dumps(reg));self.assertEqual(report(root)['prebind_all']['pending'],1)
   row=root/'I-test-unbound';row.mkdir();(row/'manifest.json').write_text(json.dumps(reg|dict(status='unbound_no_checked_route')));r=report(root)['prebind_all'];self.assertEqual((r['launched'],r['pending'],r['confirmed']),(1,0,0))
