"""Per-target base placement, full precision: put an exposed edge at (r,0) facing the arm.
Run CMD=view or CMD=push; for PUSH declare world DIR_DEG and DIST_MM before execution.
"""
import json, math, os, sys
import numpy as np
import pile_pick as p
from push_try import load

from pathlib import Path
_od=Path(sys.argv[1]).parent
if _od.parent.name=='F':
    import datetime,time
    _deadline=datetime.datetime(2026,12,18,15,tzinfo=datetime.timezone.utc).timestamp()
    if time.time()>=_deadline:
        print(json.dumps(dict(status='deadline_before_world_construction',physics_ticks=0)),flush=True);sys.exit(0)
if _od.parent.name=='F' and (_od.parent/'rotation.request').exists():
    # Explicit safe scheduling boundary. The prior row has returned and been committed by the owner.
    # Do NOT start a planner or apply controls. The coordinator can now stop just this bounded lane.
    import time
    with (_od/'not_started_for_lane_rotation.json').open('x') as _s:json.dump(dict(physics_ticks=0,reason='planned lane rotation, before world construction'),_s)
    while True:time.sleep(10)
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
if env['CMD']=='grasp':
    # Planner-only: choose swept bands using the actual jaw table and jaw-parallel heading ranks.
    # Keep the named target and input pile unchanged; original physical criteria and native dynamics are unchanged.
    env.update(JAW_PARALLEL='1',KEEP_FIRST_LIFT='1')
    # Use a raised edge for thin slanted parts rather than closing vertically on empty space.
    loc=p.shape_points(texts[t]);dims=np.ptp(loc,axis=0);thin=int(np.argmin(dims));up=abs(float(p.quat_rot(poses[t,3:])[2,thin]));edge_ok=dims[thin]<=.012 and dims.max()>=.028 and .55<up<.9999 and wp[t][:,2].max()-p.TABLE_Z>.015
    if edge_ok and _od.parent.name=='F':
        import subprocess
        planfile=_od/'edge_plan.json'
        with (_od/'edge_preflight.log').open('x') as out:
            try:ret=subprocess.run([sys.executable,'-u',str(p.HERE/'edge_pinch.py'),str(planfile)],env=dict(env,F_RANK_EDGE='1'),stdout=out,stderr=subprocess.STDOUT,timeout=100).returncode
            except subprocess.TimeoutExpired:ret=124
        ep=json.loads(planfile.read_text()) if ret==0 and planfile.exists() else {}
        if ep.get('status')=='ok':env.update({k:ep[k] for k in ('PILE_YAW_DEG','OFFX','OFFY','TILT_JSON')})
        elif os.environ.get('F_QUEUE')=='edge':
            print(json.dumps(dict(status='edge_preflight_'+str(ep.get('status','timeout_or_process_error')),physics_ticks=0,planner_rc=ret)),flush=True);sys.exit(0)
if env['CMD']=='push':
    g = wp[t][:,:2] @ np.array([[c,s],[-s,c]]) + o
    th = math.radians(float(env['DIR_DEG']))
    if _od.parent.name=='F' and int(_od.name.split('-')[1])>=107:
        # Freeze the intended shift from original geometry before motion. Route the pusher through the clearest of 16 approach corridors.
        from scipy.spatial import cKDTree
        other=np.vstack([g for i,g in enumerate(wp) if i!=t]);me=wp[t];bottom=me[:,2].min();other=other[other[:,2]>bottom+.0015];L=float(env['DIST_MM'])*.001;tree=cKDTree(other[:,:2]) if len(other) else None
        best=None
        for pa0 in np.linspace(0,2*np.pi,16,endpoint=False):
            u=np.array([np.cos(pa0),np.sin(pa0)]);side=np.array([-u[1],u[0]]);rel=me[:,:2]-a; back_extent=float(np.max(-rel@u));back=a-u*(back_extent+.014);delta=other[:,:2]-back
            rear=(np.abs(delta@side)<.012)&(delta@u>-.012)&(delta@u<.006+back_extent)&(other[:,2]>bottom+.006)
            ap_h=float(other[rear,2].max()-bottom) if rear.any() else 0.;sweep=np.vstack([me[:,:2]+u*L*s for s in np.linspace(0,1,7)]);clear=float(tree.query(sweep)[0].min()) if tree is not None else 1.
            key=(not rear.any(),clear,-ap_h);best=max(best,(key,float(pa0),clear,ap_h)) if best else (key,float(pa0),clear,ap_h)
        key,pa,clearance,approach_height=best;fallback=not bool(key[0]);
        if not fallback:th=float(pa)+yaw
        declaration=dict(target=t,requested_shift_mm=float(env['DIST_MM']),world_angle_deg=math.degrees(th),fixed_before_motion=True,geometry_fallback=fallback,swept_clearance_mm=1000*clearance,approach_height_mm=1000*approach_height)
        with (_od/'push_direction_declaration.json').open('x') as out:json.dump(declaration,out,indent=2)
        env['DIR_DEG']=repr(math.degrees(th))
    xy = (g.max(0)+g.min(0))/2 + float(env['DIST_MM'])*.001*np.array([math.cos(th),math.sin(th)])
    env['GOAL'] = ','.join(map(lambda x:repr(float(x)), xy))
    # Shard C: preflight a local patch/single closed-jaw stroke. No physical commands
    # have occurred yet. Keep the requested displacement; freeze the final exact goal downstream.
    from pathlib import Path
    import subprocess
    od=Path(sys.argv[1]).parent
    if od.parent.name=='F' and od.parent.parent.name=='overnight-20261218':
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
if _od.parent.name=='F' and time.time()>=_deadline:
    print(json.dumps(dict(status='deadline_after_planning_before_dynamics',physics_ticks=0)),flush=True);sys.exit(0)
os.execve(sys.executable, [sys.executable,'-u',str(p.HERE/'dense_run.py'),sys.argv[1]],env)
