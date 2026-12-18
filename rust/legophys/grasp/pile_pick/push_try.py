"""PUSH candidate scan + driver for dense piles (four-command examples; impacts helper).
scan : push_try.py scan PILE_DIR [N]          -> ranked JSON lines of (target, dir, goal, clearance) for top parts
run  : push_try.py run PILE_DIR TARGET OUT.npz [PUSH_MM] [DIR_DEG]
Placement: dense_run.py's default (rigid yaw PILE_YAW_DEG, target on the near edge at R_TARGET 0.20 m) - recorded.
Direction: the clearest of 16 (cmd_try.py's rule): swept part footprint over PUSH_MM must stay clear of other parts
(min xy distance), and the pusher band behind the part must be free of parts above 6 mm. A part is 'top' if no other
part has points above its top within its xy footprint (+1 mm)."""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pile_pick import shape_points, world_points, quat_rot


def load(d):
    d = Path(d); pj = json.loads((d / "pile.json").read_text())
    P = np.asarray(pj["final_poses_xyzwxyz"], float)
    texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    return pj, P, texts


def plan(wp, T, L):
    me = wp[T]; c = (me.min(0) + me.max(0)) / 2
    zb = float(me[:, 2].min())
    oth = np.vstack([wp[j] for j in range(len(wp)) if j != T])
    oth = oth[oth[:, 2] > zb + 0.0015]   # obstacles: material above the target's bottom (not the parts it rests on)
    if not len(oth):
        oth = np.array([[9.0, 9.0, 0.0]])
    rel = me[:, :2] - c[:2]; best = None
    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
        u = np.array([math.cos(a), math.sin(a)])
        ext = float((rel @ -u).max())
        sw = np.vstack([rel + c[:2] + u * L * s for s in np.linspace(0, 1, 7)])
        dmin = float(min(np.min(np.linalg.norm(oth[::2, None, :2] - sw[None, ::4, :], axis=2)), 1.0))
        back = c[:2] - u * (ext + 0.014); perp = np.array([-u[1], u[0]]); rb = oth[:, :2] - back
        band = (np.abs(rb @ perp) < 0.012) & (rb @ u > -0.012) & (rb @ u < 0.006 + ext) & (oth[:, 2] > zb + 0.006)
        lowp = float(oth[band][:, 2].max()) if band.any() else 0.0
        score = dmin if lowp < 0.006 else -1.0
        if best is None or score > best[0]:
            best = (score, a, u, dmin, lowp)
    return c, best


def is_top(wp, T):
    me = wp[T]; lo, hi = me[:, :2].min(0) - 1e-3, me[:, :2].max(0) + 1e-3; top = me[:, 2].max()
    for j, o in enumerate(wp):
        if j == T:
            continue
        m = np.all((o[:, :2] >= lo) & (o[:, :2] <= hi), axis=1)
        if m.any() and o[m, 2].max() > top - 1e-3:
            return False
    return True


if __name__ == "__main__":
    mode, pdir = sys.argv[1], sys.argv[2]
    pj, P, texts = load(pdir)
    shapes = [shape_points(t) for t in texts]; wp = world_points(P, shapes)
    if mode == "scan":
        L = 0.030; out = []
        for T in range(len(P)):
            if not is_top(wp, T):
                continue
            me = wp[T]; h = float(me[:, 2].max() - me[:, 2].min()); size = float(np.ptp(me[:, :2], axis=0).max())
            if h < 0.005 or size > 0.040:      # need a face to push low on; avoid long plates
                continue
            c, b = plan(wp, T, L)
            if b[0] < 0.004:
                continue
            out.append(dict(target=T, part=pj["plan"][T]["part_id"], h_mm=h * 1e3, size_mm=size * 1e3, clear_mm=b[3] * 1e3,
                            band_z_mm=b[4] * 1e3, dir_deg=math.degrees(b[1])))
        out.sort(key=lambda r: -r["clear_mm"])
        for r in out[: int(sys.argv[3]) if len(sys.argv) > 3 else 10]:
            print(json.dumps(r))
    else:
        T = int(sys.argv[3]); out = sys.argv[4]; L = float(sys.argv[5]) * 1e-3 if len(sys.argv) > 5 else 0.030
        env = dict(os.environ, PILE=str(Path(pdir)), TARGET=str(T), CMD="push")
        # reproduce dense_run's placement to plan the push in the placed frame
        import dense_tilt, pile_pick as _pp
        if "PILE_YAW_DEG" not in env:
            # rotate the pile so the target is on the edge facing the robot (+x side, target toward the base)
            cen = np.vstack(wp)[:, :2].mean(0); p = wp[T][:, :2].mean(0); dv = p - cen
            env["PILE_YAW_DEG"] = repr(math.degrees(math.pi - math.atan2(dv[1], dv[0])))
            env.pop("OFFX", None); env.pop("OFFY", None)
        yaw = math.radians(float(env["PILE_YAW_DEG"]))
        if "OFFX" not in env:
            Pr = dense_tilt._place_P(P, yaw, np.zeros(2)); wpr = world_points(Pr, shapes)
            cen = np.vstack(wpr)[:, :2].mean(0); p = wpr[T][:, :2].mean(0)
            dv = (p - cen) / max(np.linalg.norm(p - cen), 1e-9); off = -float(env.get("R_TARGET", "0.20")) * dv - p
            env["OFFX"], env["OFFY"] = f"{off[0]:.5f}", f"{off[1]:.5f}"
        P2 = dense_tilt._place_P(P, yaw, np.array([float(env["OFFX"]), float(env["OFFY"])]))
        wp2 = world_points(P2, shapes)
        c, b = plan(wp2, T, L)
        u = b[2]
        if len(sys.argv) > 6:
            a = math.radians(float(sys.argv[6])); u = np.array([math.cos(a), math.sin(a)])
        g = c[:2] + u * L
        env["GOAL"] = f"{g[0]:.5f},{g[1]:.5f}"
        print(json.dumps(dict(target=T, push_dir_deg=math.degrees(math.atan2(u[1], u[0])), clear_mm=b[3] * 1e3, band_z_mm=b[4] * 1e3,
                              goal=env["GOAL"], offx=env["OFFX"], offy=env["OFFY"])), flush=True)
        sys.exit(subprocess.run([sys.executable, "-u", str(HERE / "dense_run.py"), out], env=env).returncode)
