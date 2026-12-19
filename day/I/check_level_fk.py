"""Read-only FK regression using captured, non-held-out s1929 pose before descent. No dynamics, no generated data."""
from collect import root,robot as robot_path,tools
from level_face import FaceIK,face_angle
import legophys.robot_file as rf
from pile_pick import quat_rot
import numpy as np,json
p=root/'I00087-s1929-b52-held-place';m=json.loads((p/'manifest.json').read_text());z=np.load(p/'episode.npz');i=int(np.flatnonzero(z['phase']=='place')[0]);q=z['q'][i];R=quat_rot(z['bodies'][i,m['target'],3:]);w,robot=rf.load(str(robot_path));site=np.asarray(robot.site_pose(w,'grasp',q.tolist()));face=m['declared_landing_face'];axis,sg=face['local_up_axis'],face['sign'];f=FaceIK(w,robot,m['target'],(axis,sg),quat_rot);f.local=quat_rot(site[3:]).T@(sg*R[:,axis]);q1,err=f.solve(site[:3],np.array([0.,0.,1.]),q);print('starting signed face tilt',face_angle(R,axis,sg),'reachable',q1 is not None,'position error m',err)
if q1 is not None:
 x=np.asarray(robot.site_pose(w,'grasp',np.r_[q1,q[5]].tolist()));tilt=np.rad2deg(np.arccos(np.clip((quat_rot(x[3:])@f.local)[2],-1,1)));print('predicted tilt deg',tilt);assert tilt<2 and err<.001
