"""Fresh private PLACE pickup only: rescue a radial plan with no swept-clear approach.
Same reserved body, unmodified pile in its local frame; choose the rigid base layout before tick zero.
"""
import json,math,signal,time
from contextlib import contextmanager
from pathlib import Path
RULE='place.private-pick-part-frame.v1'
# Of the original 1400 s acquisition wall cap, the slowest successful private
# pickup in the first ten needed 1241 s. Reserve that time for actual dynamics.
SEARCH_S=140.
LAYOUT_S=20.
# Geometry helpers may catch Exception for individual degenerate hulls. A wall
# timeout must never be swallowed and mislabeled as a completed geometry check.
class LayoutBudget(BaseException):pass

@contextmanager
def timebox(seconds):
    previous=signal.getsignal(signal.SIGALRM)
    if signal.getitimer(signal.ITIMER_REAL)!=(0.,0.):raise RuntimeError('unexpected preexisting alarm')
    def expired(*_):raise LayoutBudget()
    signal.signal(signal.SIGALRM,expired)
    try:
        signal.setitimer(signal.ITIMER_REAL,seconds);yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
ROOT=Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218/I/continuous-001')

def reservation(out,env,root=ROOT):
    p=Path(out); row=p.parent.parent
    if not (p.name=='episode.npz' and p.parent.name=='acquisition' and row.parent==root and env.get('DAY_I_CONTINUOUS')=='1' and env.get('GRASP_ONLY')=='1' and env.get('CMD')=='grasp'):return None
    m=json.loads((row/'manifest.json').read_text()); assert m['status']=='generating' and m['command']==m['collection_intent']=='place' and m['target']==int(env['TARGET']) and m['attempt_id']==row.name
    return row

def search(T,placements,plan,radial_plan=None):
    tried=[];deadline=time.monotonic()+SEARCH_S;it=iter(placements)
    while True:
        left=deadline-time.monotonic()
        if left<=0:break
        try:
            with timebox(left):tag,yaw,off=next(it)
        except StopIteration:break
        except LayoutBudget:
            tried.append(dict(layout=None,outcome='layout_generation_budget'));break
        left=deadline-time.monotonic()
        if left<=0:break
        started=time.monotonic()
        try:
            with timebox(min(LAYOUT_S,left)):opts,counts=(radial_plan if tag.startswith('sweep-base-') and radial_plan else plan)(T,yaw,off)
        except LayoutBudget:
            tried.append(dict(layout=tag,outcome='geometry_search_budget',elapsed_s=time.monotonic()-started));continue
        tried.append(dict(layout=tag,outcome='completed_clear_candidate' if opts else 'completed_no_clear_candidate',elapsed_s=time.monotonic()-started,counts={k:v for k,v in counts.items() if k!='why'}))
        if opts:
            cand=opts[0];assert cand['target']==T
            ee=dict(PILE_YAW_DEG=repr(math.degrees(yaw)),OFFX=repr(float(off[0])),OFFY=repr(float(off[1])))
            if cand.get('tilt_json'):ee['TILT_JSON']=cand['tilt_json']
            else:ee['HEADING_IDX']=str(cand['heading_idx'])
            return ee,dict(selected=tag,candidate=cand,trials=tried)
    return {},dict(selected=None,trials=tried)

def approach_provenance(detail,swept,env,T):
    if detail['selected']=='keep_original_swept_vertical':
        c=swept.get('chosen') or {};last=(swept.get('trials') or [{}])[-1]
        match=(c.get('target')==T and str(c.get('heading_idx'))==env.get('HEADING_IDX') and last.get('target')==T and last.get('side_deg')==float(env.get('SIDE_DEG',0)) and last.get('radius_m')==float(env['R_TARGET']) and last.get('counts',{}).get('graspable',0)>0)
        return dict(disposition='retained_parent_plan',planned_approach_check='completed_clear' if match else 'not_evidenced',clear=True if match else None)
    if detail['selected'] is not None:
        assert detail['candidate']['target']==T and detail['trials'][-1]['outcome']=='completed_clear_candidate'
        return dict(disposition='selected_rescue_plan',planned_approach_check='completed_clear',clear=True)
    # The fallback driver chooses its actual heading against the settled scene.
    # A rejected layout or timed-out search is not a check of that issued path.
    return dict(disposition='original_same_target_fallback',planned_approach_check='no_matching_completed_check',clear=None)

def prepare(out,env,P,texts,T,yaw,off):
    row=reservation(out,env)
    if row is None:return
    started=time.monotonic();swept=json.loads((row/'acquisition'/'manifest.json').read_text())['initial_geometry_hint']['swept']
    receipt=dict(policy=RULE,target=T,parent=row.name,original_radial_yaw_deg=math.degrees(yaw),geometry_wall_budget_s=SEARCH_S,per_layout_budget_s=LAYOUT_S)
    if env.get('HEADING_IDX') is not None:
        receipt.update(selected='keep_original_swept_vertical',trials=[])
    else:
        import dense_tilt as dt,pick_plan as pp,pile_pick as p,numpy as np
        from i_route_sweep import RouteSweep
        # First use the inexpensive settled-check geometry on rigid base layouts,
        # before costly oblique IK. Rotate pile+rim, never a brick in the pile.
        cache={};local=p.shape_points(texts[T])@p.quat_rot(P[T][3:]).T+P[T][:3];centre=(local.max(0)+local.min(0))[:2]/2
        rz=lambda ang:np.array([[math.cos(ang),-math.sin(ang)],[math.sin(ang),math.cos(ang)]])
        anchor=rz(yaw)@centre+off
        def radial_plan(t,y,o):
            w,robot=dt._robot();Q=dt._place_P(P,y,o);s=RouteSweep(robot.doc,Q,texts,t,cache);home=np.asarray(w.joints());lo,hi=w.arm_limits()[5];opened=lo+float(env.get('OPEN_FRAC',.3))*(hi-lo)
            pts=pp._local_points([texts[t]],pp.dense_points,cache)[0]@p.quat_rot(Q[t][3:]).T+Q[t][:3];checks=[]
            for k,h in enumerate(pp.headings(Q[t])):
                g=pp.grasp_pose(w,robot,pts,h,home);check=s.check(w,home,g[1],g[0],opened,pp.CLOSE) if g else dict(clear=False,phase='ik');checks.append(dict(heading_idx=k,**check))
                if check['clear']:return [dict(target=t,heading_idx=k,heading_deg=math.degrees(h))],dict(headings=checks)
            return [],dict(headings=checks)
        def layouts():
            for deg in (0,90,-90,180):
                y=yaw+math.radians(deg);yield f'sweep-base-{deg}',y,anchor-rz(y)@centre
            yield 'original-layout-local-section',yaw,off
            _,placements=dt.offsets(P,texts,T,radii=(.20,.17),azimuths=(0.,25.,-25.))
            for r,az,y,o in placements:yield f'part-frame-r{r}-az{az}',y,o
        patch,detail=search(T,layouts(),lambda t,y,o:dt.plan_one(t,y,o,geometry_cache=cache),radial_plan=radial_plan);env.update(patch);receipt.update(detail)
        if str(detail['selected']).startswith('sweep-base-'):env['I_SETTLED_SWEEP_HEADING']='1'
        receipt['cached_local_shapes']={fn.__name__:len(entries) for fn,entries in cache.items()}
    receipt.update(approach_provenance(receipt,swept,env,T),private_path_planning_wall_s=time.monotonic()-started)
    env['I_PICKUP_TICK_TIMING']='1'
    if receipt['disposition']=='original_same_target_fallback':env['I_COMPARE_JAW_OBSTRUCTION']='1'
    receipt['applied_env']={k:env.get(k) for k in ('PILE_YAW_DEG','OFFX','OFFY','TILT_JSON','HEADING_IDX')}
    with (row/'acquisition'/'pickup_path.json').open('x') as f:json.dump(receipt,f,indent=2,allow_nan=False)
