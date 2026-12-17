"""Dense-pile top-part grasp audit (Matt: every dense pile has uncovered top parts, yet 37/40 have 0 vertical grasps).
For every reachable part with nothing above it (pick_plan 'covered' rule false), per heading, the rule that rejects
it with numbers, for (A) the current rules and (B) PAD-STOP: the fingertips may rest on lower parts - the pad
bottom is raised to 1.1 mm above the highest other-part point under the jaw bands (SWEPT_MARGIN 1 mm + 0.1), which is
then accepted if the contact patch on the target [pad bottom, min(pad top, target top)] clipped to the full-width
side band is >= 2 mm tall and reaches at least the target's COM height. jaw_band in (B) only counts obstacle points
ABOVE the raised pad bottom; ik and swept are rerun at the raised site.
usage: ROBOT_FILE=... PILE_ROOT=... dense_top.py LIST OUT.jsonl [a b]"""
import json, math, os, sys, time, importlib
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = os.environ["PILE_ROOT"].rstrip("/") + "/"
piles = [l.strip() for l in open(sys.argv[1]) if l.strip()]
a_, b_ = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(piles))
PATCH_MIN = float(os.environ.get("PATCH_MIN_MM", "2")) * 1e-3


def check(w, robot, vols, q0, opened, D, me, c, near, h, top, com_z, padstop):
    import pick_plan as pp
    gx = np.array([math.cos(h), math.sin(h)]); gy = np.array([-gx[1], gx[0]])
    half = float(np.abs((me[:, :2] - c[:2]) @ gx).max())
    if 2 * half > pp.MAX_GRASP_WIDTH:
        return dict(rule="width", width_mm=round(2 * half * 1e3, 1))
    contact, _ = pp.grasp_contact(D, h)
    if contact is None:
        return dict(rule="width", note="no full-width band")
    g = dict(pp.grasp_contact.last); b_lo, b_hi = g["band_mm"][0] * 1e-3, g["band_mm"][1] * 1e-3
    ro = near[:, :2] - c[:2]; aa, bb = ro @ gx, ro @ gy
    inband = (np.abs(aa) >= half - 1e-4) & (np.abs(aa) <= half + pp.JAW_BAND) & (np.abs(bb) <= pp.JAW_HALF_WIDTH)
    site = float(contact[2]); info = {}
    if padstop:
        under = inband & (near[:, 2] < top)
        z_rest = float(near[under, 2].max()) if under.any() else -1.0
        pad_bot = max(site - pp.PAD_BELOW_SITE, z_rest + 0.0011)
        site = pad_bot + pp.PAD_BELOW_SITE
        lo_, hi_ = max(pad_bot, b_lo), min(site + pp.PAD_ABOVE_SITE, top, b_hi)
        info = dict(pad_bottom_mm=round(pad_bot * 1e3, 2), patch_mm=round((hi_ - lo_) * 1e3, 2), patch_top_minus_com_mm=round((hi_ - com_z) * 1e3, 2),
                    rest_on_mm=round(z_rest * 1e3, 2) if under.any() else None)
        if hi_ - lo_ < PATCH_MIN or hi_ < com_z:
            return dict(rule="patch", **info)
        blk = inband & (near[:, 2] >= pad_bot)
    else:
        blk = inband & (near[:, 2] > top - pp.JAW_DEPTH)
    if blk.any():
        k = int(np.argmax(near[blk, 2]))
        return dict(rule="jaw_band", blocker_z_minus_top_mm=round((near[blk, 2][k] - top) * 1e3, 2),
                    blocker_lateral_mm=round(float(np.abs(bb[blk][k])) * 1e3, 2), n_pts=int(blk.sum()), **info)
    pos = np.r_[contact[:2], site]

    def ik(p, seed):
        q, ep, er, ok = robot.ik(w, "grasp", list(map(float, p)), h, seed=list(map(float, seed)))
        return np.asarray(q[:5]) if ok else None
    at = ik(pos, np.r_[q0[:5], opened])
    if at is None:
        return dict(rule="ik", **info)
    above = None
    for dz in np.arange(0.05, 0.0149, -0.0025):
        above = ik(pos + [0, 0, dz], np.r_[at, opened])
        if above is not None:
            break
    if above is None:
        return dict(rule="ik", note="no approach >= 15 mm", **info)
    segs = (("approach", pp._segment(np.r_[q0[:5], opened], np.r_[above, opened], 16)), ("descend", pp._segment(np.r_[above, opened], np.r_[at, opened], 16)),
            ("close", pp._segment(np.r_[at, opened], np.r_[at, pp.CLOSE], 8)))
    for nm, path in segs:
        for s_, q in enumerate(path):
            links = w.arm_fk(list(map(float, q)))
            hit, who = vols.hits(links, near)
            if hit.any():
                p_ = near[hit]
                return dict(rule="swept", segment=nm, step=s_, link=int(np.bincount(who[hit]).argmax()),
                            hit_z_minus_top_mm=round(float(p_[:, 2].max() - top) * 1e3, 2), hit_z_minus_pad_bottom_mm=round(float(p_[:, 2].max() - (site - pp.PAD_BELOW_SITE)) * 1e3, 2),
                            hit_xy_from_target_mm=round(float(np.linalg.norm(p_[:, :2] - c[:2], axis=1).min()) * 1e3, 1), n_pts=int(hit.sum()), **info)
    return dict(rule="ok", site_mm=round(site * 1e3, 2), **info)


for rel in piles[a_:b_]:
    t0 = time.time()
    os.environ["PILE"] = ROOT + rel; os.environ.setdefault("ARM_DT", "0.002")
    import pile_pick, pick_plan as pp
    importlib.reload(pile_pick); importlib.reload(pp)
    from pile_pick import shape_points, world_points, exposure, quat_rot
    w, robot, pj, texts, rim = pile_pick.build()
    pile_pick.control(w, w.joints()); w.step(round(0.5 / w.dt))
    doc = json.loads(pile_pick.ROBOT.read_text())
    lim = np.asarray(w.arm_limits()); opened = lim[5, 0] + 0.3 * (lim[5, 1] - lim[5, 0])
    P = np.asarray(w.poses()); q0 = np.asarray(w.joints(), float)
    wp = world_points(P, [shape_points(t) for t in texts]); wd = world_points(P, [pp.dense_points(t) for t in texts])
    vols = pp.ArmVolumes(doc)
    out = []
    for i in range(len(P)):
        if exposure(i, wp, margin=0.003, depth=0.0)[0]:
            continue
        me = wp[i]; c = (me.min(0) + me.max(0)) / 2; top = float(me[:, 2].max())
        man = json.loads(texts[i]); com_z = float((P[i][:3] + quat_rot(P[i][3:]) @ np.asarray(man["inertial"]["center_of_mass_m"]))[2])
        r = dict(i=i, part=pj["plan"][i]["part_id"], top_mm=round(top * 1e3, 1), r_mm=round(float(np.hypot(*c[:2])) * 1e3, 1))
        if not (pp.REACH[0] <= np.hypot(c[0], c[1]) <= pp.REACH[1]):
            r["A"] = r["B"] = [dict(rule="reach")]; out.append(r); continue
        if float(np.abs(quat_rot(P[i][3:])[2, :]).max()) < pp.FLAT_VERTICAL:
            r["A"] = r["B"] = [dict(rule="flat")]; out.append(r); continue
        others = np.vstack([wd[j] for j in range(len(P)) if j != i])
        near = others[np.linalg.norm(others[:, :2] - c[:2], axis=1) < 0.15]
        for key, ps in (("A", False), ("B", True)):
            r[key] = [dict(heading=k, **check(w, robot, vols, q0, opened, wd[i], me, c, near, h, top, com_z, ps)) for k, h in enumerate(pp.headings(P[i]))]
        out.append(r)
    order = ["reach", "flat", "width", "patch", "jaw_band", "ik", "swept", "ok"]
    best = lambda L: max((x["rule"] for x in L), key=order.index)
    res = dict(pile=rel, uncovered=len(out), A_ok=sum(best(r["A"]) == "ok" for r in out), B_ok=sum(best(r["B"]) == "ok" for r in out),
               A_rules={k: sum(best(r["A"]) == k for r in out) for k in order}, B_rules={k: sum(best(r["B"]) == k for r in out) for k in order},
               parts=out, wall_s=time.time() - t0)
    open(sys.argv[2], "a").write(json.dumps(res) + "\n")
    print(rel, "uncovered", res["uncovered"], "A_ok", res["A_ok"], "B_ok", res["B_ok"], res["A_rules"], res["B_rules"], f"{res['wall_s']:.0f}s", flush=True)
