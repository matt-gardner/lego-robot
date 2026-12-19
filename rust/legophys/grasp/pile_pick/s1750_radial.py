"""Per-target base placement, full precision: put an exposed edge at (r,0) facing the arm.
Run CMD=view or CMD=push; for PUSH declare world DIR_DEG and DIST_MM before execution.
"""
import json, math, os, sys
import numpy as np
import pile_pick as p
from push_try import load

pj, poses, texts = load(os.environ['PILE'])
wp = p.world_points(poses, [p.shape_points(t) for t in texts])
t = int(os.environ['TARGET'])
a = (wp[t].max(0) + wp[t].min(0))[:2]/2
v = a - np.vstack(wp)[:,:2].mean(0)
yaw = math.pi - math.atan2(v[1],v[0]) + math.radians(float(os.environ.get('SIDE_DEG',0)))
yd = math.degrees(yaw); yaw = math.radians(yd)
r = float(os.environ.get('R_TARGET', 0.20))
c,s = math.cos(yaw),math.sin(yaw)
o = np.array([r,0]) - np.array([[c,-s],[s,c]])@a
env = dict(os.environ, PILE_YAW_DEG=repr(yd),OFFX=repr(float(o[0])),OFFY=repr(float(o[1])))
if env.get('DAY_I_CONTINUOUS')=='1' and env.get('GRASP_ONLY')=='1' and env['CMD']=='grasp' and '/I/continuous-001/' in sys.argv[1]:
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'day/I'))
    from private_pick_path import prepare
    prepare(sys.argv[1],env,poses,texts,t,yaw,o)
if env['CMD']=='push':
    g = wp[t][:,:2] @ np.array([[c,s],[-s,c]]) + o
    th = math.radians(float(env['DIR_DEG']))
    xy = (g.max(0)+g.min(0))/2 + float(env['DIST_MM'])*.001*np.array([math.cos(th),math.sin(th)])
    env['GOAL'] = ','.join(map(lambda x:repr(float(x)), xy))
elif env['CMD']=='view':
    env['GOAL'] = '0,0'
# For a grasp or place dense_run declares a clear reachable goal before executing.
os.execve(sys.executable, [sys.executable,'-u',str(p.HERE/'dense_run.py'),sys.argv[1]],env)
