"""Per-target base placement, full precision: put an exposed edge at (r,0) facing the arm.
Run CMD=view or CMD=push; for PUSH declare world DIR_DEG and DIST_MM before execution.
"""
import json, math, os, sys
import numpy as np
import pile_pick as p
from push_try import load

from pathlib import Path
from shard_e_generation_guard import acquire
_row=Path(sys.argv[1]).parent
if _row.parent.name=='J' and not (_row.name.startswith('Jprep-place-') and os.environ.get('CMD')=='grasp' and os.environ.get('H_PLACE_ONLY')=='1'):
    raise SystemExit('PLACE-only selector: standalone physical generation disabled')
_e_lease=acquire(_row)
if _row.parent.name=='H-continuous-001':
    from h_campaign_parity import at_parity
    if at_parity(): raise SystemExit('PLACE parity reached before private acquisition; no physics')
pj, poses, texts = load(os.environ['PILE'])
wp = p.world_points(poses, [p.shape_points(t) for t in texts])
t = int(os.environ['TARGET'])
a = (wp[t].max(0) + wp[t].min(0))[:2]/2
v = a - np.vstack(wp)[:,:2].mean(0)
yaw = math.pi - math.atan2(v[1],v[0]) + math.radians(float(os.environ.get('SIDE_DEG',0)))
yd = math.degrees(yaw); yaw = math.radians(yd)
r = float(os.environ.get('R_TARGET', 0.20))
# E: previous four upright attempts at 235 mm failed to hold their targets.
# Freeze a 215 mm base radius prospectively, matching eight historical diverse successful grips.
from pathlib import Path
if os.environ['CMD']=='grasp' and Path(sys.argv[1]).parent.parent.name=='J':
    r=.215;os.environ['R_TARGET']=repr(r)
    # Seven original grip misses had zero/one named finger during closure. Use existing
    # pinned moving-finger mesh contact-height/heading planner on fresh starts only.
    os.environ['JAW_PARALLEL']='1'
c,s = math.cos(yaw),math.sin(yaw)
o = np.array([r,0]) - np.array([[c,-s],[s,c]])@a
env = dict(os.environ, PILE_YAW_DEG=repr(yd),OFFX=repr(float(o[0])),OFFY=repr(float(o[1])))
if _row.name.startswith('Jprep-place-') and env.get('H_PLACE_ONLY')=='1':
    pre=json.loads((_row/'pickup_path_preflight.json').read_text())['candidates'][-1]
    assert pre['found'] and pre['target']==t
    env['R_TARGET']=repr(pre.get('radius_m',.215))
    env.update(PILE_YAW_DEG=repr(pre['yaw_deg']),OFFX=repr(pre['off'][0]),OFFY=repr(pre['off'][1]))
if env['CMD']=='push':
    g = wp[t][:,:2] @ np.array([[c,s],[-s,c]]) + o
    th = math.radians(float(env['DIR_DEG']))
    xy = (g.max(0)+g.min(0))/2 + float(env['DIST_MM'])*.001*np.array([math.cos(th),math.sin(th)])
    env['GOAL'] = ','.join(map(lambda x:repr(float(x)), xy))
    # Shard C: preflight a local patch/single closed-jaw stroke. No physical commands
    # have occurred yet. Keep the requested displacement; freeze the final exact goal downstream.
    from pathlib import Path
    import subprocess
    od=Path(sys.argv[1]).parent
    if od.parent.name=='H-continuous-001' and od.parent.parent.name=='day-20261218':
        pa=th-yaw; side=np.array([-math.sin(pa),math.cos(pa)]); width=np.ptp((wp[t][:,:2]-a)@side)
        pe=dict(os.environ,PILE_DIR_DEG=repr(math.degrees(pa)),LOCAL_OFF_MM=repr(float(min(.32*width,.018)*1000)),RAD_M=repr(r),GOAL_SHIFT_MM=env['DIST_MM'],STROKE_MM=repr(float(env['DIST_MM'])+7))
        with (od/'local_push_preflight.log').open('x') as outp:
            # Keep target, desired pile direction and displacement fixed; vary only arm base radius.
            for rad in dict.fromkeys((r,.255,.28,.19)):
                pe['RAD_M']=repr(float(rad)); print('candidate base radius',rad,file=outp,flush=True)
                try:ret=subprocess.run([sys.executable,'-u',str(p.HERE/'s1750_clean_push.py'),str(od)],env=pe,stdout=outp,stderr=subprocess.STDOUT,timeout=18).returncode
                except subprocess.TimeoutExpired:ret=124
                if ret==0:break
        if ret==0:
            lp=json.loads((od/'plan.json').read_text());env.update(lp['placement']);env.update(GOAL=','.join(repr(float(x)) for x in lp['goal_xy_m']),PUSH_CORRECT='0',PUSH_LOCAL_PLAN=str(od/'plan.json'))
elif env['CMD']=='view':
    env['GOAL'] = '0,0'
# For a grasp or place dense_run declares a clear reachable goal before executing.
os.execve(sys.executable, [sys.executable,'-u',str(p.HERE/'dense_run.py'),sys.argv[1]],env)
