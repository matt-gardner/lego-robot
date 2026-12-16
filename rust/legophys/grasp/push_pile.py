"""Arm pushes through a settled catalog pile (ENGINE PROBE). Native robot file + native IK; no MuJoCo.

    LEGOPHYS_SERVO_IMPLICIT=1 PYTHONPATH=src python rust/legophys/grasp/push_pile.py PILE_DIR [--speed-mm-s 50] [--height-mm 8] [--out f.json]

The pile (pile.json final poses, pieces/ manifests) is translated to PILE_OFFSET in front of the arm and held
1 s (settle drift recorded). The closed gripper then sweeps a straight line through the pile centre at
--height-mm above the table (joint-space ramp between IK waypoints every 5 mm), then retracts upward.
Reports: max arm penetration, max part speed, max part kinetic energy, parts lost (non-finite, below table,
off table), deepest pile overlap at the end, wall time per tick.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")]
from legophys import robot_file  # noqa: E402

ROBOT = REPO / "rust/legophys/robot/so101.legophys-robot.json"
PILE_OFFSET = np.array([.23, .01, 0.])
TABLE_Z = -.003


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pile", type=Path)
    ap.add_argument("--speed-mm-s", type=float, default=50.)
    ap.add_argument("--height-mm", type=float, default=8.)
    ap.add_argument("--max-parts", type=int, default=40)
    ap.add_argument("--out")
    a = ap.parse_args()
    pile = json.loads((a.pile / "pile.json").read_text())
    pieces = a.pile.parent / "pieces"
    w, robot = robot_file.load(ROBOT)
    ids, masses = [], []
    for row, pose in list(zip(pile["plan"], pile["final_poses_xyzwxyz"]))[:a.max_parts]:
        text = (pieces / f"{row['part_id']}.json").read_text()
        ids.append(w.add_catalog_part(text, (np.asarray(pose[:3]) + PILE_OFFSET).tolist(), pose[3:]) - 1)
    masses = np.array([p["mass_kg"] for p in w.body_mass_properties()])[ids] if hasattr(w, "body_mass_properties") else None
    q0 = np.asarray(w.joints())
    w.control(q0.tolist())
    p0 = np.asarray(w.poses())[ids, :3]
    t0 = time.time()
    w.step(round(1. / w.dt))
    settle_drift = float(np.linalg.norm(np.asarray(w.poses())[ids, :3] - p0, axis=1).max())
    P = np.asarray(w.poses())[ids, :3]
    c = P.mean(0)
    half = float(np.abs(P[:, :2] - c[:2]).max()) + .03
    z = TABLE_Z + a.height_mm * 1e-3 + .0024
    radial = math.atan2(c[1], c[0])
    perp = np.array([-math.sin(radial), math.cos(radial), 0.])
    start, end = c + perp * half, c - perp * half
    start[2] = end[2] = z
    closed = w.arm_limits()[5][0]
    seed = np.r_[q0[:5], closed]
    path = []
    for k in range(int(np.linalg.norm(end - start) / .005) + 1):
        p = start + (end - start) * k / max(1, int(np.linalg.norm(end - start) / .005))
        q, err, _, ok = robot.ik(w, "grasp", p.tolist(), radial + math.pi / 2, seed=list(seed))
        if not ok:
            print(json.dumps({"status": "ik_unreachable", "at": p.tolist(), "err_m": err}))
            return
        seed = np.r_[q[:5], closed]
        path.append(seed.copy())
    above = robot.ik(w, "grasp", (start + [0, 0, .06]).tolist(), radial + math.pi / 2, seed=list(path[0]))[0]
    w.control(list(np.r_[above[:5], closed]))
    w.step(round(1.5 / w.dt))
    w.control(list(map(float, path[0])))
    w.step(round(1. / w.dt))
    seg_ticks = max(1, round(.005 / (a.speed_mm_s * 1e-3) / w.dt))
    depth, vmax, lost, peak, peak_hist = 0., 0., set(), None, None
    hmax = 0.
    import collections
    hist = collections.deque(maxlen=200)
    import os
    WATCH = [float(x) for x in os.environ["PUSH_WATCH"].split(",")] if os.environ.get("PUSH_WATCH") else None
    if WATCH:
        WATCH[2] = int(WATCH[2])
    watch_log = []
    EXPORT = [float(x) for x in os.environ.get("PUSH_EXPORT", "").split(",") if x]
    exports = []
    ledger_on = bool(WATCH) and os.environ.get("PUSH_LEDGER") == "1"
    if ledger_on:
        w.configure_impulse_ledger(True)
    ticks0 = w.tick
    tw = time.time()
    # Goals ramp linearly between consecutive IK waypoints over seg_ticks, so the closed gripper sweeps at
    # --speed-mm-s. A goal step per waypoint made the servo jump each 5 mm at ~0.3 m/s and then stop.
    q_prev = np.asarray(path[0], float)
    for q in path[1:] + [np.r_[robot.ik(w, "grasp", (end + [0, 0, .06]).tolist(), radial + math.pi / 2, seed=list(path[-1]))[0][:5], closed]]:
        q = np.asarray(q, float)
        for _j in range(seg_ticks):
            w.control(list(map(float, q_prev + (q - q_prev) * ((_j + 1) / seg_ticks))))
            w.step(1)
            depth = max(depth, float(w.arm_depth()))
            v = np.asarray(w.velocities())[ids, :3]
            sp = np.linalg.norm(v, axis=1)
            hmax = max(hmax, float(np.linalg.norm(v[:, :2], axis=1).max()))
            hist.append((w.time, sp, [list(c) for c in w.current_arm_contacts()]))
            for te in EXPORT:
                if abs(w.time - te) < w.dt / 2:
                    PP, VV = np.asarray(w.poses()), np.asarray(w.velocities())
                    exports.append({"t": w.time, "schema": "pile-state-v1 (fasttests load_state compatible bodies)",
                                    "note": "pile-only export from push_pile (arm removed); velocities = World.velocities() rows",
                                    "bodies": [{"id": i + 1, "name": prow["part_id"], "manifest_path": str(pieces / f"{prow['part_id']}.json"),
                                                "pose_xyz_wxyz": PP[i].tolist(), "vel": VV[i].tolist()}
                                               for i, prow in zip(ids, pile["plan"])],
                                    "arm_poses": w.arm_poses(), "arm_contacts": [list(c) for c in w.current_arm_contacts()]})
            if WATCH and WATCH[0] <= w.time <= WATCH[1]:
                b = WATCH[2]
                led = (w.impulse_ledger(b).get("last_native_interval") or {}) if ledger_on else {}
                prs = [[p["producer"], p["a"].get("link_id"), p["a"].get("body_id"), p["b"].get("body_id"),
                        sum(x * x for x in p["normal_impulse_on_b_world_ns"]) ** .5, p["signed_gap_m"], p["speculative"]]
                       for p in led.get("pairs", []) if p.get("phase") == "solver_final"]
                prs = [x for x in prs if x[4] > 1e-9]
                watch_log.append({"t": round(w.time, 4), "speed": float(sp[ids.index(b - 1)]),
                                  "v": v[ids.index(b - 1)].tolist(),
                                  "contacts": [list(c) for c in w.current_contacts_with_methods() if b in c[:2]],
                                  "arm_contacts_all": [list(c) for c in w.current_arm_contacts()],
                                  "ledger_rows": prs,
                                  "top_speeds": sorted(((float(s), i + 1) for s, i in zip(sp, ids)), reverse=True)[:4]})
            if float(sp.max()) > vmax:
                k = int(sp.argmax())
                peak_hist = [(round(t, 4), float(s[k]), [c for c in ac if c[1] == ids[k] + 1]) for t, s, ac in list(hist)[-120::4]]
                peak = {"t": w.time, "part_index": ids[k], "v_m_s": v[k].tolist(),
                        "z_mm": float(np.asarray(w.poses())[ids[k]][2] * 1e3),
                        "arm_contacts": [list(c) for c in w.current_arm_contacts() if c[1] == ids[k] + 1]}
            vmax = max(vmax, float(sp.max()))
            P = np.asarray(w.poses())[ids]
            for i, p in zip(ids, P):
                if not np.isfinite(p).all() or p[2] < TABLE_Z - .02 or np.abs(p[:2]).max() > .5:
                    lost.add(i)
        q_prev = q
    push_ticks = w.tick - ticks0
    wall = time.time() - tw
    w.step(round(2. / w.dt))
    deepest = max([-g for _, _, g in w.current_contacts()], default=0.) * 1e3
    rep = {"record_kind": "ENGINE_PROBE_NOT_DEMONSTRATION", "pile": str(a.pile), "parts": len(ids),
           "speed_mm_s": a.speed_mm_s, "height_mm": a.height_mm, "robot_file_sha256": robot.sha256,
           "settle_drift_mm": settle_drift * 1e3, "arm_depth_max_mm": depth * 1e3, "part_speed_max_m_s": vmax, "part_horizontal_speed_max_m_s": hmax, "peak": peak, "peak_history": peak_hist, "watch": watch_log,
           "parts_lost": sorted(lost), "final_deepest_overlap_mm": deepest,
           "push_ticks": push_ticks, "ms_per_tick_push": wall / max(1, push_ticks) * 1e3, "wall_total_s": time.time() - t0}
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    for e in exports:
        Path(f"{a.out or 'push'}.state_t{e['t']:.4f}.json").write_text(json.dumps(e, indent=1))


if __name__ == "__main__":
    main()
