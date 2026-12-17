"""Pick-reliability survey on accepted production piles (perf's pile_pick + pp_record, A's unified arm wheel).
Per pile: build + settle 0.5 s, choose the highest exposed reachable flat-ish target that fits the jaw, choose a clear
table goal near it, run pp_record (subprocess, ARM_DT, OPEN_FRAC), then analyse slip, neighbours, untouched movers and
speed anomalies. usage: pick_survey.py LISTFILE OUTDIR [start end]"""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/"
ARM_DT = os.environ.get("ARM_DT", "0.002")
OPEN_FRAC = os.environ.get("OPEN_FRAC", "0.3")


def select(pile):
    os.environ["PILE"] = pile; os.environ["ARM_DT"] = ARM_DT
    import importlib, pile_pick
    importlib.reload(pile_pick)
    from pile_pick import build, shape_points, world_points, exposure, quat_rot
    w, robot, pj, texts, rim = build()
    w.control(list(w.joints())); w.step(round(0.5 / w.dt))
    P = np.asarray(w.poses()); locs = [shape_points(t) for t in texts]; wp = world_points(P, locs)
    cands = []
    for i in range(len(P)):
        lo, hi = wp[i].min(0), wp[i].max(0); r = float(np.hypot(*((lo[:2] + hi[:2]) / 2)))
        if not (0.14 <= r <= 0.29):
            continue
        ext = (hi - lo) * 1e3
        zz = abs(quat_rot(P[i][3:])[2, 2])
        if min(ext[0], ext[1]) > 24 or zz < 0.7 or min(ext[:2]) < 3:
            continue
        n, _ = exposure(i, wp, margin=0.003, depth=0.0)
        if n == 0:
            cands.append((hi[2], i, r, ext.round(1).tolist()))
    cands.sort(reverse=True)
    others = np.vstack(wp)
    out = []
    for tgt in cands[:5]:
        best = None
        txy = (wp[tgt[1]].min(0)[:2] + wp[tgt[1]].max(0)[:2]) / 2
        for rr in np.arange(0.15, 0.26, 0.01):
            for a in np.radians(np.arange(-70, 71, 5)):
                g = np.array([rr * math.cos(a), rr * math.sin(a)])
                clr = float(np.linalg.norm(others[:, :2] - g, axis=1).min())
                if clr >= 0.03 and (best is None or np.linalg.norm(g - txy) < best[1]):
                    best = (g, float(np.linalg.norm(g - txy)), clr)
        if best:
            out.append(dict(n_cands=len(cands), target=tgt[1], part=pj["plan"][tgt[1]]["part_id"], top_mm=tgt[0] * 1e3,
                            ext_mm=tgt[3], goal=best[0].tolist(), goal_clear_mm=best[2] * 1e3, transport_mm=best[1] * 1e3))
    return out


def analyse(npz):
    d = np.load(npz, allow_pickle=True)
    rep = json.loads(str(d["result"]))
    if rep.get("status"):
        return rep
    from pile_pick import quat_rot
    T = int(d["target"]); ph = d["phase"]; B = d["bodies"]; L = d["links"]; t = d["t"]
    def rel(link, body):
        R = quat_rot(link[3:]); return R.T @ (body[:3] - link[:3]), R.T @ quat_rot(body[3:])
    idx = [i for i, p in enumerate(ph) if p in ("lift", "transport", "place")]
    p0, R0 = rel(L[idx[0]][4], B[idx[0]][T]); sl, sa = 0.0, 0.0
    for i in idx:
        p, R = rel(L[i][4], B[i][T])
        sl = max(sl, float(np.linalg.norm(p - p0) * 1e3)); sa = max(sa, float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))))
    rep["slip_mm"] = sl; rep["slip_deg"] = sa
    touch = json.loads(str(d["touch"])); touched = set()
    for fr in touch:
        for a, b in fr:
            touched.add(int(b) - 1)
    s0 = int(np.searchsorted(t, 0.5 - 1e-9))
    disp = np.linalg.norm(B[s0:, :, :3] - B[s0][None, :, :3], axis=2).max(0) * 1e3
    movers = [int(i) for i in np.where(disp > 1.0)[0] if i != T]
    rep["arm_touched_bodies"] = sorted(i for i in touched if i != T and i >= 0)
    rep["movers_gt1mm_untouched_by_arm"] = [i for i in movers if i not in touched]
    # speed anomalies: per-frame speed of bodies not touched by the arm and not the target
    v = np.linalg.norm(np.diff(B[:, :, :3], axis=0), axis=2) / np.diff(t)[:, None]
    mask = np.array([i != T and i not in touched for i in range(B.shape[1])])
    vm = v[:, mask]
    k = np.unravel_index(int(vm.argmax()), vm.shape)
    rep["untouched_peak_speed_mm_s"] = float(vm.max() * 1e3); rep["untouched_peak_at"] = [float(t[k[0] + 1]), str(ph[k[0] + 1])]
    rest = [i for i, p in enumerate(ph) if p in ("settle", "rest")]
    rep["settle_rest_peak_speed_mm_s"] = float(v[[i - 1 for i in rest if i > 0]].max() * 1e3) if rest else None
    return rep


def main():
    piles = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(piles))
    for rel in piles[a:b]:
        pile = ROOT + rel; seed = rel.split("/")[1]
        t0 = time.time()
        sels = select(pile)
        res = dict(pile=rel, status="no_target", n_tried=0)
        for sel in sels:
            res = dict(pile=rel, select=sel, n_tried=res.get("n_tried", 0) + 1)
            env = dict(os.environ, PILE=pile, TARGET=str(sel["target"]), GOAL=",".join(map(str, sel["goal"])),
                       ARM_DT=ARM_DT, OPEN_FRAC=OPEN_FRAC)
            npz = out / f"{seed}.npz"
            r = subprocess.run([sys.executable, str(HERE / "pp_record.py"), str(npz)], env=env, capture_output=True, text=True)
            (out / f"{seed}.log").write_text(r.stdout[-20000:] + "\n" + r.stderr[-20000:])
            if r.returncode != 0 or not npz.exists():
                try:
                    res.update(json.loads(r.stdout[r.stdout.rfind("{"):]))
                except Exception:
                    res["status"] = f"record_failed rc={r.returncode}"
                if res.get("status") == "ik_unreachable":
                    continue
            else:
                res.update(analyse(str(npz)))
            break
        res["wall_s"] = time.time() - t0
        with open(out / "survey.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print(seed, json.dumps({k: res.get(k) for k in ("status", "picked", "placed", "slip_mm", "final_xy_error_mm")}), flush=True)


if __name__ == "__main__":
    main()
