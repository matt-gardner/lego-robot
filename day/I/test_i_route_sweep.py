import json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick'))
import dense_tilt as dt,pile_pick as p
from i_route_sweep import RouteSweep,count_contacts
class RouteTests(unittest.TestCase):
 def test_native_clear_and_obstructed(self):
  w,robot=dt._robot();doc=json.loads(p.ROBOT.read_text());q=np.asarray(w.joints());text=json.dumps(dict(shapes=[dict(kind='box',pose=dict(xyz=[0,0,0],quat=[1,0,0,0]),half_extents_m=[.0001]*3)]));P=np.array([[.2,0,.03,1,0,0,0],[1,1,1,1,0,0,0]])
  sweep=RouteSweep(doc,P,[text,text],0);self.assertTrue(sweep.check(w,q,q,q,q[5],q[5])['clear']);li,k,pos,R,data,_=next(g for g in sweep.vol.geoms if g[0]==4 and g[1]=='mesh');link=w.arm_fk(q.tolist())[4];P[1,:3]=np.asarray(link[:3])+p.quat_rot(link[3:])@(pos+R@data.points.mean(0));blocked=RouteSweep(doc,P,[text,text],0).check(w,q,q,q,q[5],q[5]);self.assertFalse(blocked['clear']);self.assertEqual(blocked['phase'],'approach');self.assertEqual(blocked['other_piece_indices'],[1]);self.assertEqual(w.time,0.)
 def test_same_tick_contact_not_bin_union(self):
  r={};T=3
  for contacts in [[(4,4),(5,9),(4,9)],[(5,4)],[(4,4),(5,4)],[(4,4),(5,4)],[]]:count_contacts(r,'hold',contacts,T)
  s=r['hold'];self.assertEqual((s['ticks'],s['neighbor_jaw_ticks'],s['bilateral_target_ticks'],s['longest_bilateral_run'],s['current_bilateral_run']),(5,1,2,2,0));self.assertEqual(s['neighbor_ticks_by_native_id'],{9:1})
