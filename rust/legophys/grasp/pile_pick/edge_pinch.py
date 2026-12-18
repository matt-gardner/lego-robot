"""Edge pinch of a plate from the side (Matt): approach horizontally toward a raised/overhanging edge, jaw axis along
the plate normal (one pad on top, one underneath), pinching the plate thickness; lift straight up.
Per-target base pose: pile yaw grid x target radius; first pose whose grasp, approach line and lift are all IK-feasible.
usage: PILE=.. TARGET=.. edge_pinch.py OUT.json   (OUT is a base_search-style record with TILT_JSON for bs_run.py)"""
import itertools, json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dense_tilt, pick_plan
from pile_pick import shape_points, world_points, quat_rot

T = int(os.environ["TARGET"])
d0 = Path(os.environ["PILE"]); pj = json.loads((d0 / "pile.json").read_text())
texts = [(d0.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
P0 = np.asarray(pj["final_poses_xyzwxyz"], float)
w, robot = dense_tilt._robot()
q0 = np.asarray(w.joints(), float)
INSET = float(os.environ.get("EDGE_INSET_MM", "7")) * 1e-3     # pad overlap onto the plate from the edge


def frame(P):
    R = quat_rot(P[T][3:]); k = int(np.argmax(np.abs(R[2, :]))); u = R[:, k] * np.sign(R[2, k])
    D = np.asarray(pick_plan.dense_points(texts[T])) @ R.T + P[T][:3]
    return u, D


def plan(P):
    u, D = frame(P)
    mid = D.mean(0)
    s = (D - mid) @ u                                   # thickness coordinate
    inplane = (D - mid) - np.outer(s, u)
    # raised edge: highest points; outward in-plane direction from the plate centre
    top = D[:, 2] >= D[:, 2].max() - 0.003
    e = inplane[top].mean(0); e = e / np.linalg.norm(e)
    edge_pt = mid + inplane[top].mean(0)
    contact = edge_pt - e * INSET + u * float(s.mean() - (s.max() + s.min()) / 2)   # mid-thickness, inset from edge
    # 5-DOF arm: the approach must lie in the arm plane -> retreat direction = horizontal toward the base
    eb = -np.array([contact[0], contact[1], 0.0]); eb /= np.linalg.norm(eb)
    if float(e @ eb) < math.cos(math.radians(float(os.environ.get("EDGE_ALIGN_DEG", "50")))):
        return None, "edge_not_facing_base"
    e = eb
    u = u - (u @ e) * e; u /= np.linalg.norm(u)
    # site rotation: vertical reference at heading 0 maps world z -> retreat dir (e), jaw axis (1,0,0) -> u
    az = math.atan2(contact[1], contact[0])
    qv, ep, er, ok = robot.ik(w, "grasp", [0.2 * math.cos(az), 0.2 * math.sin(az), 0.06], 0.0, seed=list(map(float, q0)))
    if not ok:
        return None, "ik_vertical_ref"
    Rv = quat_rot(np.asarray(robot.site_pose(w, "grasp", qv)[3:]))
    g0 = np.array([1.0, 0, 0]); z = np.array([0, 0, 1.0])
    F0 = np.c_[g0, np.cross(z, g0), z]
    for sgn in (1.0, -1.0):                              # pads are symmetric: jaw axis +/- plate normal
        uu = sgn * u
        rot = np.c_[uu, np.cross(e, uu), e] @ F0.T @ Rv
        try_ = _try(rot, contact, e, uu)
        if try_[0] is not None:
            return try_
    return try_


def _try(rot, contact, e, u):
    def ik(pos, seed):
        q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), 0.0, seed=list(map(float, seed)), desired_rot=[list(map(float, r)) for r in rot])
        return np.asarray(q[:5]) if ok else None
    at = ik(contact, q0)
    if at is None:
        if os.environ.get("EP_DEBUG"):
            print("ik_at", np.round(contact, 3), round(float(np.hypot(*contact[:2])), 3), np.round(e, 2), np.round(u, 2), file=sys.stderr)
        return None, "ik_at"
    # F ranks the ACTUAL high pregrasp used by pp_record.highest(), not a shorter surrogate.
    candidates=np.arange(.05,.0149,-.0025) if os.environ.get('F_RANK_EDGE')=='1' else (.03,.04,.02)
    for dz in candidates:
        ab = ik(contact + e * dz, np.r_[at, q0[5]])
        if ab is not None:
            break
    else:
        return None, "ik_approach"
    lift = ik(contact + np.array([0, 0, 0.03]), np.r_[at, q0[5]])
    if lift is None:
        return None, "ik_lift"
    tilt = dict(contact=contact.tolist(), n=e.tolist(), u=u.tolist(), rot=rot.tolist(), heading=0.0, lift_up=True,
                plane_dev_deg=0.0, pad_depth_mm=INSET * 1e3, jaw_clear_mm=3.5, mode="edge_pinch")
    if rank_edge:
        qi=np.r_[at,op]; qa=np.r_[ab,op]; jaw_h=1.;hits=0
        target_hits=0;pre=np.linspace(np.r_[q0[:5],op],qa,19);path=[*pre,*np.linspace(qa,qi,10),*np.linspace(qi,np.r_[at,lim[0]],4)]
        for ix,qx in enumerate(path):
            links=w.arm_fk(qx.tolist());focus=np.asarray(links[4][:3]);neighbors=other_w[np.linalg.norm(other_w-focus,axis=1)<.14]
            if len(neighbors):hits+=int(arm_vol.hits(links,neighbors)[0].sum())
            if os.environ.get('F_RANK_EDGE')=='1' and ix<len(pre):target_hits+=int(arm_vol.hits(links,target_w)[0].sum())
            for k,verts in zip((4,5),jaw_vertices):jaw_h=min(jaw_h,float((verts@quat_rot(np.asarray(links[k][3:])).T+links[k][:3])[:,2].min()))
        tilt['named_target_hits_before_pregrasp']=target_hits;tilt['actual_pregrasp_distance_mm']=dz*1000;tilt['sampled_approach_score']=[round(max(0.,-.003-jaw_h)*1000,3),target_hits,hits];tilt['sampled_min_jaw_world_z_m']=jaw_h
    return tilt, "ok"


wp0 = world_points(P0, [shape_points(t) for t in texts])
p = wp0[T][:, :2].mean(0)
why = {};rank_edge=Path(sys.argv[1]).parent.name.startswith('C-edge-') or os.environ.get('F_RANK_EDGE')=='1';best=None;feasible=0
if rank_edge:
    import jaw_geom,pile_pick
    doc=json.loads(pile_pick.ROBOT.read_text());arm_vol=pick_plan.ArmVolumes(doc);jaw_vertices=[jaw_geom._verts(doc,k) for k in (4,5)];lim=w.arm_limits()[5];op=float(lim[0]+float(os.environ.get('OPEN_FRAC','.3'))*(lim[1]-lim[0]));other=np.vstack([pts for i,pts in enumerate(wp0) if i!=T]);
# Compare genuinely different approaches when a feasible start would plow through neighbors.
ys=list(range(0,360,15));rs=list(np.round(np.arange(.30,.47,.02),2));grid=list(itertools.product(ys,rs))
if os.environ.get('F_RANK_EDGE')=='1':
    ordered=sorted(ys,key=lambda d:((d%90)//15,d//90));grid=[(y,r) for r in (.36,.38,.34,.40,.32,.42,.30,.44,.46) for y in ordered]
for k,(yd,r) in enumerate(grid):
    yaw = math.radians(yd); c, s_ = math.cos(yaw), math.sin(yaw)
    off = np.array([r, 0.0]) - np.array([c * p[0] - s_ * p[1], s_ * p[0] + c * p[1]])
    P = dense_tilt._place_P(P0, yaw, off)
    if rank_edge:
        rot_w=np.array([[c,-s_,0],[s_,c,0],[0,0,1.]]);other_w=other@rot_w.T+np.r_[off,0.];target_w=wp0[T]@rot_w.T+np.r_[off,0.]
    tilt, st = plan(P)
    why[st] = why.get(st, 0) + 1
    if tilt:
        rec = dict(status="ok", target=T, part=pj["plan"][T]["part_id"], stage="edge_pinch", tried=k + 1,
                   PILE_YAW_DEG=repr(math.degrees(yaw)), OFFX=repr(float(off[0])), OFFY=repr(float(off[1])), TILT_JSON=json.dumps(tilt))
        if not rank_edge:break
        feasible+=1; score=tuple(tilt['sampled_approach_score'])
        if best is None or score<best[0]:best=(score,rec)
        if not any(score) or feasible>=8:break
else:
    rec = dict(status="no_feasible_pose", target=T, why_counts=why)
if best is not None:
    score,rec=best;rec['feasible_scored']=feasible;rec['sampled_score']=list(score)
    if score[0]>0:rec['status']='sampled_jaw_below_table';rec['note']='geometry planning miss, not a physical negative; no projected action executed'
open(sys.argv[1], "w").write(json.dumps(rec) + "\n")
print(json.dumps(dict(rec, TILT_JSON="...") if "TILT_JSON" in rec else rec))
