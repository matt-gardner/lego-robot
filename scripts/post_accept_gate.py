"""Post-accept stability gate (coordinator decision): restore each accepted pile's end world.snapshot on
the SAME build, continue 5 s, reject if any body's net displacement > 1 mm. Every pile records max net and
path; piles with max net > 0.1 mm are flagged "not fully at rest" (not rejected).
Run AFTER ejection_gate.py. Writes per-pile gate-post-accept.json (reused if present for the same native),
keeps the pre-gate list once as accepted-pre-stability.json, and rewrites accepted.json.

Configuration (environment; defaults reproduce the established rule byte-for-byte):
  POST_ACCEPT_SECONDS    continuation length (default 5)
  POST_ACCEPT_REJECT_MM  reject if any body's net displacement exceeds this (default 1)
  POST_ACCEPT_FLAG_MM    flag "not fully at rest" above this net displacement (default 0.1)
  POST_ACCEPT_PATH_MM    optional: reject if any body's translation PATH within any sliding 1 s window exceeds this
  POST_ACCEPT_ROT_RAD    optional: reject if any body's rotation PATH within any sliding 1 s window exceeds this
                         (path criteria use poses sampled at 30 fps; catches chattering parts with small net motion)
  POST_ACCEPT_WORKERS    parallel piles (default 1). Each pile is an independent restored world, so per-pile results
                         do not depend on the worker count; results are collected in input order.
  POST_ACCEPT_COLD=1     also run a COLD pass: rebuild the pile from pile.json (sha-checked manifests, final poses,
                         zero velocity, same rim) and apply the same rule; a pile is rejected if either pass fails.
                         Cold results go to <sidecar>-cold.json (off by default; defaults are unchanged).
Non-default durations or enabled path criteria use their own sidecar name; existing sidecars are never overwritten.
usage: post_accept_gate.py RUN_DIR"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import legophys
import legophys._native

from so101.pile_catalog import store_for

SECONDS = float(os.environ.get("POST_ACCEPT_SECONDS", 5.))
REJECT_M = float(os.environ.get("POST_ACCEPT_REJECT_MM", 1.)) * 1e-3
FLAG_M = float(os.environ.get("POST_ACCEPT_FLAG_MM", .1)) * 1e-3
PATH_M = float(os.environ["POST_ACCEPT_PATH_MM"]) * 1e-3 if os.environ.get("POST_ACCEPT_PATH_MM") else None
ROT_RAD = float(os.environ["POST_ACCEPT_ROT_RAD"]) if os.environ.get("POST_ACCEPT_ROT_RAD") else None
WORKERS = int(os.environ.get("POST_ACCEPT_WORKERS", 1))
USE_PATH = PATH_M is not None or ROT_RAD is not None
COLD = os.environ.get("POST_ACCEPT_COLD") == "1"
FPS, WINDOW_S = 30, 1.
native = hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()
gate_name = (f"post_accept_gate.py: {SECONDS:g} s continuation from end snapshot, reject max net > {REJECT_M * 1e3:g} mm, "
             f"flag > {FLAG_M * 1e3:g} mm")
if USE_PATH:
    parts = ([f"translation path > {PATH_M * 1e3:g} mm"] if PATH_M is not None else []) + \
            ([f"rotation path > {ROT_RAD:g} rad"] if ROT_RAD is not None else [])
    gate_name += f"; reject {' or '.join(parts)} in any sliding {WINDOW_S:g} s window ({FPS} fps poses)"
if COLD:
    gate_name += "; + cold rebuild pass (pile.json poses, zero velocity, same rim) with the same rule; reject if either pass fails"


def sidecar_name():
    if SECONDS == 5. and not USE_PATH:
        return "gate-post-accept.json"  # historical name for the established rule
    return f"gate-post-accept-{SECONDS:g}s{'-path30fps' if USE_PATH else ''}.json"


def decide(r):
    """Decision from stored measurements (thresholds may differ from the run that wrote a cached sidecar)."""
    r["rejected"] = r["max_net_mm"] > REJECT_M * 1e3
    r["not_fully_at_rest"] = r["max_net_mm"] > FLAG_M * 1e3
    if USE_PATH:
        r["rejected_path"] = PATH_M is not None and r["max_window_path_mm"] > PATH_M * 1e3
        r["rejected_rot"] = ROT_RAD is not None and r["max_window_rot_rad"] > ROT_RAD
        r["rejected"] = r["rejected"] or r["rejected_path"] or r["rejected_rot"]
    return r


def max_window(seg):
    """seg: (n_segments, n_bodies) per-frame path increments -> per-body max sum over any WINDOW_S window."""
    k = min(len(seg), round(WINDOW_S * FPS))
    c = np.vstack([np.zeros(seg.shape[1]), np.cumsum(seg, 0)])
    return (c[k:] - c[:-k]).max(0)


def check_build(d):
    p = json.loads((d / "pile.json").read_text())
    if p["engine"]["native_sha256"] != native:
        raise RuntimeError(f"{d}: written by {p['engine']['native_sha256'][:12]}, running {native[:12]} (same build required)")
    return p


def cached(g):
    if g.exists():
        r = json.loads(g.read_text())
        if r.get("native_sha256") == native and r.get("seconds") == SECONDS:
            return decide(r)
        raise RuntimeError(f"{g}: existing sidecar for another build/duration; refusing to overwrite")
    return None


def measure(d):
    """WARM pass: continue the saved end world (velocities and solver state included)."""
    p = check_build(d)
    g = d / sidecar_name()
    r = cached(g)
    if r is not None:
        return r
    w = legophys.World.restore((d / "world.snapshot").read_bytes())
    r = continue_and_measure(w, p)
    r.pop("_initial_pose_err_m")  # warm sidecar keeps its established schema
    g.write_text(json.dumps(r, indent=1))
    return r


def cold_sidecar_name():
    return sidecar_name()[:-len(".json")] + "-cold.json"


def cold_world(p):
    """Rebuild from pile.json: parts from the shared catalog (sha-checked), final poses, zero velocity, same rim boxes."""
    objects = store_for(p["pile_eligible_list"]["path"]) / "objects"
    texts, w = {}, None
    for pl, ps in zip(p["plan"], p["final_poses_xyzwxyz"]):
        pid = pl["part_id"]
        if pid not in texts:
            b = (objects / f"{pl['manifest_sha256']}.json").read_bytes()
            if hashlib.sha256(b).hexdigest() != pl["manifest_sha256"]:
                raise RuntimeError(f"manifest hash mismatch for {pid}")
            texts[pid] = b.decode()
        xyz, q = [float(v) for v in ps[:3]], [float(v) for v in ps[3:]]
        if w is None:
            w = legophys.World.from_catalog_part(texts[pid], xyz=xyz, wxyz=q)
            for c, h in ((p.get("scene") or {}).get("rim") or {}).get("boxes", []):
                w.add_static_box([float(v) for v in c], [float(v) for v in h], [1., 0., 0., 0.])
        else:
            w.add_catalog_part(texts[pid], xyz, q)
    return w


def measure_cold(d):
    """COLD pass: what an RL reset that rebuilds the pile from pile.json would see."""
    p = check_build(d)
    g = d / cold_sidecar_name()
    r = cached(g)
    if r is not None:
        return r
    w = cold_world(p)
    r = continue_and_measure(w, p)
    r.update(cold_rebuild=True, cold_rebuild_pose_err_m=r.pop("_initial_pose_err_m"))
    g.write_text(json.dumps(r, indent=1))
    return r


def measure_both(d):
    return measure(d), (measure_cold(d) if COLD else None)


def continue_and_measure(w, p):
    total = round(SECONDS / w.dt)
    legacy = set(range(10, round(SECONDS / w.dt / 10) * 10 + 1, 10))  # established 10-tick net/path sampling
    frames = {round(k / FPS / w.dt) for k in range(1, int(SECONDS * FPS) + 1)} if USE_PATH else set()
    P0 = np.asarray(w.poses())
    init_err = float(np.abs(P0[:, :3] - np.asarray(p["final_poses_xyzwxyz"])[:, :3]).max())
    x0 = P0[:, :3]; prev = x0; path = np.zeros(len(x0))
    fx, fq = [P0[:, :3]], [P0[:, 3:]]
    t = 0
    for e in sorted(legacy | frames):
        if e > total and e not in legacy:
            break
        w.step(e - t); t = e
        P = np.asarray(w.poses())
        if e in legacy:
            x = P[:, :3]; path += np.linalg.norm(x - prev, axis=1); prev = x
        if e in frames:
            fx.append(P[:, :3]); fq.append(P[:, 3:])
    net = np.linalg.norm(prev - x0, axis=1)
    i = int(net.argmax())
    r = {"native_sha256": native, "seconds": SECONDS, "max_net_mm": float(net[i] * 1e3), "max_path_mm": float(path.max() * 1e3),
         "worst_part": p["plan"][i]["part_id"], "worst_index": i,
         "n_bodies_net_gt_0p1mm": int((net > FLAG_M).sum()), "n_bodies_net_gt_1mm": int((net > REJECT_M).sum()),
         "movers_gt_0p1mm": [[p["plan"][j]["part_id"], round(float(net[j] * 1e3), 3)] for j in np.argsort(-net) if net[j] > FLAG_M][:20]}
    if USE_PATH:
        X, Q = np.asarray(fx), np.asarray(fq)
        dtr = np.linalg.norm(np.diff(X, axis=0), axis=2)
        dot = np.clip(np.abs((Q[1:] * Q[:-1]).sum(2)), 0., 1.)
        drot = 2. * np.arccos(dot)
        wp, wr = max_window(dtr), max_window(drot)
        jp, jr = int(wp.argmax()), int(wr.argmax())
        r.update(path_fps=FPS, window_s=WINDOW_S, frames=int(len(X) - 1),
                 max_window_path_mm=float(wp[jp] * 1e3), window_path_worst_part=p["plan"][jp]["part_id"], window_path_worst_index=jp,
                 max_window_rot_rad=float(wr[jr]), window_rot_worst_part=p["plan"][jr]["part_id"], window_rot_worst_index=jr,
                 window_movers=[[p["plan"][j]["part_id"], round(float(wp[j] * 1e3), 3), round(float(wr[j]), 4)]
                                for j in np.argsort(-wp)[:20]])
    decide(r)
    r["_initial_pose_err_m"] = init_err
    return r


def main():
    run = Path(sys.argv[1])
    A = json.loads((run / "accepted.json").read_text())
    if gate_name in A.get("gates", []):
        sys.exit("accepted.json already has the post-accept gate")
    pre = run / "accepted-pre-stability.json"
    if not pre.exists():
        pre.write_text(json.dumps(A, indent=1))
    dirs = [run / e["pile"] for e in A["accepted"]]
    if WORKERS > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(WORKERS)
        results = pool.imap(measure_both, dirs)  # ordered: same output order as the serial path
    else:
        pool, results = None, map(measure_both, dirs)
    keep, rej = [], []
    try:
        for e, (r, c) in zip(A["accepted"], results):
            e = dict(e, post_accept_max_net_mm=r["max_net_mm"], post_accept_max_path_mm=r["max_path_mm"],
                     post_accept_worst_part=r["worst_part"], not_fully_at_rest=r["not_fully_at_rest"])
            if USE_PATH:
                e.update(post_accept_max_window_path_mm=r["max_window_path_mm"], post_accept_max_window_rot_rad=r["max_window_rot_rad"],
                         post_accept_rejected_path=r["rejected_path"], post_accept_rejected_rot=r["rejected_rot"])
            rejected = r["rejected"]
            if c is not None:
                e.update(post_accept_rejected_warm=r["rejected"], post_accept_rejected_cold=c["rejected"],
                         post_accept_cold_max_net_mm=c["max_net_mm"], post_accept_cold_worst_part=c["worst_part"],
                         post_accept_cold_not_fully_at_rest=c["not_fully_at_rest"])
                if USE_PATH:
                    e.update(post_accept_cold_max_window_path_mm=c["max_window_path_mm"],
                             post_accept_cold_max_window_rot_rad=c["max_window_rot_rad"],
                             post_accept_cold_rejected_path=c["rejected_path"], post_accept_cold_rejected_rot=c["rejected_rot"])
                rejected = rejected or c["rejected"]
            (rej if rejected else keep).append(e)
            line = {"pile": e["pile"], "max_net_mm": round(r["max_net_mm"], 4), "rejected": rejected}
            if c is not None:
                line.update(cold_max_net_mm=round(c["max_net_mm"], 4), rejected_warm=r["rejected"], rejected_cold=c["rejected"])
            print(json.dumps(line), flush=True)
    except RuntimeError as err:
        sys.exit(str(err))
    finally:
        if pool:
            pool.close(); pool.join()
    A.update(accepted=keep, rejected_post_accept=rej, gates=A.get("gates", []) + [gate_name],
             post_accept_native_sha256=native)
    (run / "accepted.json").write_text(json.dumps(A, indent=1))
    print(json.dumps({"accepted": len(keep), "rejected_post_accept": [e["pile"] for e in rej],
                      "not_fully_at_rest": sum(e["not_fully_at_rest"] for e in keep)}))


if __name__ == "__main__":
    main()
