import json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick'))
import dense_tilt as dt,pile_pick as p
from pick_obstruction import nearby_cloud,finger_volumes,measure
class ObstructionTests(unittest.TestCase):
 def test_target_excluded_and_distant_geometry_ignored(self):
  wp=[np.array([[.2,0,.03],[.21,0,.04]]),np.array([[.205,-.01,.035],[1,1,1]])];cloud,ids=nearby_cloud(wp,0);self.assertEqual(ids.tolist(),[1]);np.testing.assert_equal(cloud,wp[1][:1])
 def test_real_fixed_jaw_flags_foreign_material(self):
  w,robot=dt._robot();v=finger_volumes(json.loads(p.ROBOT.read_text()));q=np.array(w.joints());link=w.arm_fk(q.tolist())[4];li,k,pos,R,data,_=next(g for g in v.geoms if g[0]==4 and g[1]=='mesh');local=pos+R@data.points.mean(0);point=np.asarray(link[:3])+p.quat_rot(link[3:])@local
  e=measure(w,v,point[None],np.array([12]),q[:5],q[5],q[5]);self.assertEqual(e['score'],[1,5]);self.assertEqual(e['other_piece_indices'],[12]);self.assertEqual(measure(w,v,(point+1)[None],np.array([12]),q[:5],q[5],q[5])['score'],[0,0]);self.assertEqual(w.time,0.)
