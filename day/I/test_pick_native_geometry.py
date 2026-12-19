"""Two isolated box geometry fixtures; native robot FK/IK/swept volumes only, zero dynamics."""
import json,unittest,os,math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rust/legophys/grasp/pile_pick'))
from private_pick_path import search
class NativePlan(unittest.TestCase):
 def test_prereset_sweep_selected_and_recheck_armed(self):
  import tempfile
  from unittest.mock import patch
  from private_pick_path import prepare
  import dense_tilt as dt
  text=json.dumps(dict(shapes=[dict(kind='box',pose=dict(xyz=[0,0,0],quat=[1,0,0,0]),half_extents_m=[.008,.004,.006]) ]));poses=np.array([[0,0,.03,1,0,0,0],[.15,.1,.01,1,0,0,0]])
  with tempfile.TemporaryDirectory() as tmp:
   row=Path(tmp)/'test';d=row/'acquisition';d.mkdir(parents=True);(d/'manifest.json').write_text(json.dumps({'initial_geometry_hint':{'swept':{}}}));env={'OPEN_FRAC':'.3'}
   with patch('private_pick_path.reservation',return_value=row):prepare(d/'episode.npz',env,poses,[text,text],0,0.,np.array([.215,0.]))
   rec=json.loads((d/'pickup_path.json').read_text());self.assertEqual(rec['selected'],'sweep-base-0');self.assertTrue(rec['clear']);self.assertEqual(env['I_SETTLED_SWEEP_HEADING'],'1');self.assertEqual(dt._robot()[0].time,0.)
 def test_execution_heading_from_swept_fk(self):
  import dense_tilt as dt,pick_plan as pp,pile_pick as p
  w,robot=dt._robot();assert robot.sha256=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176';doc=json.loads(p.ROBOT.read_text());lim=np.asarray(w.arm_limits());opened=lim[5,0]+.3*(lim[5,1]-lim[5,0]);text=json.dumps(dict(shapes=[dict(kind='box',pose=dict(xyz=[0,0,0],quat=[1,0,0,0]),half_extents_m=[.008,.004,.006])]))
  poses=np.array([[0,0,.03,1,0,0,0],[.15,.10,.01,1,0,0,0]]);parts=[{'part_id':'box'}]*2
  cache={}
  def plan(t,y,o):
   args=(w,robot,doc,dt._place_P(poses,y,o),[text,text],parts,opened)
   cold=pp.plan_targets(*args,only=[t]);warm=pp.plan_targets(*args,only=[t],geometry_cache=cache);self.assertEqual(warm,cold);return warm
  plan(0,.5,[.20,.02]);self.assertEqual(len(cache[pp.dense_points]),1)
  e,r=search(0,[('native',0,[.215,0])],plan);self.assertEqual(r['selected'],'native');self.assertEqual(int(e['HEADING_IDX']),r['candidate']['heading_idx']);self.assertEqual(float(w.time),0.)
