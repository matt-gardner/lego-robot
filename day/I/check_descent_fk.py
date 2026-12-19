"""Read-only full-depth FK test on recorded non-held-out s1856 source grip. Does not step the world."""
from collect import root,robot as robot_path
from level_face import FaceIK
import legophys.robot_file as rf
from pile_pick import quat_rot,shape_points,TABLE_Z
import numpy as np,json
p=root/'I00021-s1856-b112-held-place';m=json.loads((p/'manifest.json').read_text());z=np.load(m['prefix_source']);q=z['q'][-1];body=z['bodies'][-1,m['target']];pts=shape_points(json.loads(str(z['texts']))[m['target']]);w,robot=rf.load(str(robot_path));face=m['declared_landing_face'];planner=FaceIK(w,robot,m['target'],(face['local_up_axis'],face['sign']),quat_rot);goal=np.array(m['declared_goal_xy_m']);ok,proof=planner.landing_preflight(q,body,pts,goal,TABLE_Z);print('original s1856 target',goal,'levelled descent feasible?',ok,'height stages',[(x['height_m'],x['pose_reachable']) for x in proof]);
for dx in (.015,.03,.045,.06):
 ok2,proof=planner.landing_preflight(q,body,pts,goal+[dx,0],TABLE_Z)
 if ok2:
  print('FK-only alternative at',goal+[dx,0],': all tabletop heights reachable; visibility/clearance are separate mandatory planner checks');break
