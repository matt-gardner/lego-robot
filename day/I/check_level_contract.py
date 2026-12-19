"""Read-only preflight on non-held-out s1929 and contract rejection tests; no command is executed or relabelled."""
from collect import root,robot as robot_path
from level_contract import RULE,footprint,declaration,adjudicate
from level_face import FaceIK
import legophys.robot_file as rf
from pile_pick import quat_rot,shape_points,TABLE_Z
import numpy as np,json
p=root/'I00087-s1929-b52-held-place';m=json.loads((p/'manifest.json').read_text());z=np.load(m['prefix_source']);q=z['q'][-1];body=z['bodies'][-1,m['target']];obj=json.loads(str(z['texts']))[m['target']];points=shape_points(obj);com=json.loads(obj)['inertial']['center_of_mass_m'];w,robot=rf.load(str(robot_path));face=m['declared_landing_face'];axis,sign=face['local_up_axis'],face['sign'];goal=np.array(m['declared_goal_xy_m']);support=footprint(points,com,axis,sign);solver=FaceIK(w,robot,m['target'],(axis,sign),quat_rot);ok,proof=solver.landing_preflight(q,body,points,goal,TABLE_Z,full_depth=True);print('prospective s1929 support polygon',support,'IK path probes',len(proof),'all reachable',ok);assert adjudicate(p) is None and adjudicate(root/'Iab1929v3-s1929-b52-held-place') is None;assert not footprint(np.zeros((4,3)),[0,0,0],2,1)['stable'];
if ok and support['stable']:
 c=declaration(m,(axis,sign),goal,support,proof);assert c['orientation_rule_id']==RULE and c['legacy_grader_unchanged'] and c['xy_tolerance_mm']==10 and c['face_level_tolerance_deg']==5
