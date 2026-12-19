import json, tempfile, unittest
from pathlib import Path
from private_pick_path import reservation,search

class PrivatePickTests(unittest.TestCase):
 def test_no_retarget_and_part_frame_parameters_propagate(self):
  seen=[];grip=json.dumps(dict(contact=[.20,0,.03],rot=[[1,0,0],[0,1,0],[0,0,1]],heading=0,n=[0,0,1]))
  def plan(t,y,o):
   seen.append(t);return ([] if y==0 else [dict(target=t,tilt_json=grip)],dict(why=[],swept=1))
  e,r=search(7,[('first',0,[0,0]),('second',.5,[.1,-.2])],plan);self.assertEqual(seen,[7,7]);self.assertEqual(e['TILT_JSON'],grip);self.assertEqual(float(e['OFFY']),-.2);self.assertNotIn('HEADING_IDX',e);self.assertEqual(r['selected'],'second')
 def test_exhaustion_and_original_plan_are_not_success(self):
  e,r=search(7,[('first',0,[0,0])],lambda *a:([],{}));self.assertEqual(e,{});self.assertIsNone(r['selected'])
  with self.assertRaises(AssertionError):search(7,[('first',0,[0,0])],lambda *a:([dict(target=8,heading_idx=2)],{}))
 def test_slow_layout_does_not_consume_acquisition_timeout(self):
  import signal,time
  from unittest.mock import patch
  def plan(t,y,o):
   if y==0:time.sleep(.4)
   return [dict(target=t,heading_idx=2)],{}
  with patch('private_pick_path.LAYOUT_S',.02):e,r=search(7,[('slow',0,[0,0]),('clear',1,[0,0])],plan)
  self.assertEqual(r['trials'][0]['outcome'],'geometry_search_budget');self.assertEqual(r['selected'],'clear');self.assertEqual(e['HEADING_IDX'],'2');self.assertEqual(signal.getitimer(signal.ITIMER_REAL),(0.,0.))
 def test_fallback_not_clear_and_retained_requires_matching_receipt(self):
  from private_pick_path import approach_provenance
  fb=approach_provenance(dict(selected=None,trials=[dict(outcome='geometry_search_budget')]),{}, {},7);self.assertIsNone(fb['clear']);self.assertEqual(fb['disposition'],'original_same_target_fallback')
  s=dict(chosen=dict(target=7,heading_idx=0),trials=[dict(target=7,side_deg=0,radius_m=.225,counts=dict(graspable=1))]);d=dict(selected='keep_original_swept_vertical');env=dict(HEADING_IDX='0',R_TARGET='.225');self.assertTrue(approach_provenance(d,s,env,7)['clear']);self.assertIsNone(approach_provenance(d,s,env|dict(SIDE_DEG='25'),7)['clear'])
 def test_private_only(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);d=root/'case';(d/'acquisition').mkdir(parents=True);(d/'manifest.json').write_text(json.dumps(dict(command='place',collection_intent='place',target=7,attempt_id='case',status='generating')));env=dict(DAY_I_CONTINUOUS='1',GRASP_ONLY='1',CMD='grasp',TARGET='7');self.assertEqual(reservation(d/'acquisition/episode.npz',env,root),d);self.assertIsNone(reservation(d/'episode.npz',env,root));self.assertIsNone(reservation(d/'acquisition/episode.npz',env|dict(CMD='view'),root))
