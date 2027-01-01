"""tip.py TRAJ   Told piece of a loop lesson from the start of the answer: height of its lowest and highest point, tilt against the start, distance to the finger site, jaw, phase. Read only."""
import glob, sys
import numpy as np
from pathlib import Path
from extract import DATA
import returns
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
returns.begin(); arm = returns.tools['arm']
f = glob.glob('/mnt/data/lego-planner-takeover/loop/answered/trajectories/*/traj_%s*' % sys.argv[1])[0]
t = load_trajectory(Path(f), piles=DATA / 'piles', robots=DATA / 'robot'); i = t.command['target_index']; tick0 = t.doc['correction']['decision_tick']
T, P, Q, ph = t['time_s'], t['body_poses_xyz_wxyz'][:, i].astype(float), t['joint_positions_rad'].astype(float), list(map(str, t['tick_phase']))
s = int(np.searchsorted(T, tick0 * .002 - 1e-6)); c = planner.surface_points(t.pile.part_bytes[i]); R0 = planner.rotation(P[s, 3:])
print(f, 'goal', t.command['goal_xy'])
for k in [*range(max(0, s - 12), s, 4), *range(s, len(T), 3)]:
    X = c @ planner.rotation(P[k, 3:]).T + P[k, :3]; R = planner.rotation(P[k, 3:])
    print(f'{T[k]-T[s]:5.2f} {ph[min(int(T[k]/.002), len(ph)-1)]:10s} low {(X[:,2].min()-planner.TABLE_Z)*1e3:5.1f} high {(X[:,2].max()-planner.TABLE_Z)*1e3:5.1f} tilt {np.degrees(np.arccos(np.clip((np.trace(R0.T@R)-1)/2,-1,1))):5.1f} off {np.linalg.norm(planner.box_centre(X)[:2]-t.command["goal_xy"])*1e3:5.1f} site {np.linalg.norm(X-arm.site(Q[k])[:3],axis=1).min()*1e3:5.1f} jaw {np.degrees(Q[k,5]):5.1f} handz {arm.site(Q[k])[2]*1e3:5.1f}')
