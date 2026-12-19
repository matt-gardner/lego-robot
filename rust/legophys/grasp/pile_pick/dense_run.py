"""Dense-pile pick driver: rigid pile placement (PILE_YAW_DEG about z, then OFFX/OFFY; from dense_scan/dense_tilt, or
by default the target on the near edge at radius R_TARGET), nearest clear reachable goal, then pp_record.
No pile pose is altered beyond the rigid placement; the placement is recorded in the result (offset_m, env).
usage: PILE=<pile dir> TARGET=i [PILE_YAW_DEG= OFFX= OFFY=] python dense_run.py OUT.npz  (other env -> pp_record)"""
import json, math, os, sys, runpy
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pile_pick as _pp
from pile_pick import shape_points, world_points
import dense_tilt

d = Path(os.environ["PILE"]); T = int(os.environ["TARGET"])
pj = json.loads((d / "pile.json").read_text())
P = np.asarray(pj["final_poses_xyzwxyz"], float)
texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
yaw = math.radians(float(os.environ.get("PILE_YAW_DEG", "0")))
if "OFFX" not in os.environ:
    wp = world_points(P, [shape_points(t) for t in texts])
    cen = np.vstack(wp)[:, :2].mean(0); p = wp[T][:, :2].mean(0)
    dv = (p - cen) / max(np.linalg.norm(p - cen), 1e-9)
    off = -float(os.environ.get("R_TARGET", "0.20")) * dv - p
    os.environ["OFFX"], os.environ["OFFY"] = f"{off[0]:.5f}", f"{off[1]:.5f}"
off = np.array([float(os.environ["OFFX"]), float(os.environ.get("OFFY", 0))])
P2 = dense_tilt._place_P(P, yaw, off)           # also sets pile_pick.YAW / OFFSET for the build in pp_record
if os.environ.get("START_POSES"):                # sequential clearing: the world starts from a previous run's end state
    P2 = np.load(os.environ["START_POSES"])
elif os.environ.get("START_POSES_PILE"):         # previous end state in the pile frame, re-placed at this run's base pose
    P2 = dense_tilt._place_P(np.load(os.environ["START_POSES_PILE"]), yaw, off)
os.environ["PILE_YAW_DEG"] = repr(math.degrees(yaw))   # full precision: the recorded env must rebuild the same world bit-for-bit
_pp.YAW[0] = math.radians(float(os.environ["PILE_YAW_DEG"]))   # and the world uses exactly what is recorded
goal_supplied = 'GOAL' in os.environ
if not goal_supplied:
    import pick_plan
    wpT = shape_points(texts[T]) @ _pp.quat_rot(P2[T][3:]).T + P2[T][:3]
    tgt = wpT[:, :2].mean(0)
    cands = pick_plan.goal_candidates(P2, texts, tgt, clear=float(os.environ.get("GOAL_CLEAR", "0.06")))

    def _seg_r(g):      # closest approach of the straight target->goal transport line to the arm base axis
        d = g - tgt; u = np.clip(-(tgt @ d) / max(d @ d, 1e-12), 0, 1)
        return float(np.linalg.norm(tgt + u * d))
    inside = [gc for gc in cands if _seg_r(gc[0]) >= float(os.environ.get("GOAL_MIN_PATH_R", "0.14"))]
    cands = inside or cands
    cands.sort(key=lambda gc: abs(np.linalg.norm(gc[0] - tgt) - float(os.environ.get("GOAL_DIST", "0.09"))))
    g = cands[0][0]
    os.environ["GOAL"] = f"{g[0]:.4f},{g[1]:.4f}"
    _out=Path(sys.argv[1]).parent
    if os.environ.get('CMD')=='place' and _out.parent.name=='C' and _out.parent.parent.name=='overnight-20261218':
        if os.environ.get('ALLOW_OLD_PREGRASP_PLACE')!='1':
            print(json.dumps({'status':'deferred_to_grasp_first_lane','physics_ticks':0}),flush=True);sys.exit(0)
        from shard_c_preplace import screen
        os.environ['TRANSPORT_COROTATE']='0'
        _good=screen(_out,[np.round(gc[0],4) for gc in cands[:10]])
        if not _good:
            print(json.dumps({'status':'preflight_grasp_landing_refused','physics_ticks':0}),flush=True);sys.exit(0)
        os.environ['HEADING_IDX']=str(_good['heading_idx']);os.environ['GOAL']=','.join(repr(float(x)) for x in _good['goal'])
print("dense_run: PILE_YAW_DEG", os.environ["PILE_YAW_DEG"], "OFFX", os.environ["OFFX"], "OFFY", os.environ.get("OFFY"), "GOAL", os.environ["GOAL"], flush=True)
# Shard C freezes the caller's task before the first controlled physics tick.
if Path(sys.argv[1]).parent.parent.name == 'H-continuous-001' and Path(sys.argv[1]).parent.parent.parent.name == 'day-20261218':
    frozen = dict(command=os.environ.get('CMD'),target_index=T,target_part=pj['plan'][T]['part_id'],goal_xy=os.environ['GOAL'],rigid_transform={k:os.environ[k] for k in ('OFFX','OFFY','PILE_YAW_DEG')},source_tick=0)
    if Path(sys.argv[1]).parent.name.startswith('Hprep-place-'):
        from h_place_goal import source_request
        frozen['place_goal_origin']='explicit' if goal_supplied else 'unspecified'
        if 'H_PLACE_SIGNED_FACE' in os.environ: frozen['signed_face']=os.environ['H_PLACE_SIGNED_FACE']
        source_request(frozen)  # Reject a malformed explicit command before physics.
    frozen['source_camera_parameters']='.205,0,.01,.40,145,-72'; frozen['radial_base_radius_m']=float(os.environ['R_TARGET']) if os.environ.get('R_TARGET') else None
    with (Path(sys.argv[1]).parent/'frozen_command_source.json').open('x') as out_frozen:
        json.dump(frozen,out_frozen,indent=2)
    if frozen['command']=='place':os.environ['FIXED_PLACE_GOAL']='1'
_script = "cmd_record.py" if os.environ.get("CMD") in ("view", "push") else "pp_record.py"
sys.argv = [_script, sys.argv[1]]
runpy.run_path(str(HERE / _script), run_name="__main__")
