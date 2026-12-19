"""Zero-step regressions at the ordinary landing planner using the hash-pinned 1950 held state."""
import unittest,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from h_place_goal import source_request

def probe_1950():
    from legophys import robot_file
    import pile_pick as p
    from h_place_landing import plan
    base=Path('/mnt/dockyard/lego-robot-data/outputs/h-route-repair-validation-v1');row=base/'Hprep-place-control-1950';f=row/'episode.npz';fixture=json.loads((base/'original-goal-preflight-v1.json').read_text());meta=json.loads((row/'trial.json').read_text());robot_path=Path(meta['env']['ROBOT_FILE'])
    with f.open('rb') as s:assert hashlib.file_digest(s,'sha256').hexdigest()==fixture['source_sha256']=='bf123fa4994275bcdee0d789efd681f476485fc49ab464207d379ad947cda696'
    assert hashlib.sha256(robot_path.read_bytes()).hexdigest()==meta['robot_sha256'];w,robot=robot_file.load(str(robot_path))
    with np.load(f) as z:
        T=int(z['target']);P=z['bodies'][-1];held=z['q'][-1];r=json.loads(str(z['result']));texts=json.loads(str(z['texts']))
    pts=p.world_points(P,[p.shape_points(x) for x in texts]);site=np.array(robot.site_pose(w,'grasp',held.tolist()));R=p.quat_rot(site[3:]);rel=(pts[T]-site[:3])@R;body=(P[T,:3]-site[:3])@R;tree=cKDTree(np.vstack([v[:,:2] for i,v in enumerate(pts) if i!=T]));args=(w,robot,held,rel,body,tree,np.asarray(w.arm_limits()),R,p.quat_rot(P[T,3:]),r['heading_deg'],-.17453)
    goal=fixture['goal'];sel,cand=plan(*args,*source_request(dict(goal_xy=goal,signed_face='+Z')));assert sel[3]['pan_deg']==38 and np.array_equal(sel[2],goal) and not np.array_equal(sel[2],sel[3]['predicted_xy_m']);assert cand[0]['status']=='incompatible_with_frozen_command' and 87<cand[0]['predicted_error_mm']<88
    none,_=plan(*args,*source_request(dict(goal_xy=[2.,2.],signed_face='+Z')));assert none is None
    wrong,_=plan(*args,*source_request(dict(goal_xy=goal,signed_face='-Z')));assert wrong is None
    auto,_=plan(*args,*source_request(dict(place_goal_origin='unspecified',goal_xy=goal)));assert auto[3]['pan_deg']==10 and np.array_equal(auto[2],auto[3]['predicted_xy_m'])
    return dict(physics_ticks=0,fixed_pan=sel[3]['pan_deg'],frozen_xy=sel[2].tolist(),predicted_xy=sel[3]['predicted_xy_m'],rejected_substitution_mm=cand[0]['predicted_error_mm'],wrong_face_and_unreachable_rejected=True,unspecified_first_feasible_pan=auto[3]['pan_deg'])

class GoalTests(unittest.TestCase):
    def test_ordinary_landing_routes(self):self.assertEqual(probe_1950()['physics_ticks'],0)
    def test_invalid_is_not_unspecified(self):
        for bad in ({'goal_xy':'bad'},{'goal_xy':[0,float('nan')]},{'signed_face':'Z'},{'place_goal_origin':'ambiguous'}):
            with self.assertRaises((ValueError,KeyError)):source_request(bad)
