"""Run a VIEW or PUSH command on the pile/placement of a recorded pick: cmd_try.py RUN.npz OUT.npz CMD [TARGET] [PUSH_MM]
For push, the destination is PUSH_MM (default 30) from the target centre, in the clearest direction (8 directions,
score = min distance from the swept corridor/destination footprint to other parts' points), recorded in the log."""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
d = np.load(sys.argv[1], allow_pickle=True)
res = json.loads(str(d["result"]))
env = dict(os.environ, PILE=res["pile"])
for k, v in (res.get("env") or {}).items():
    if v is None:
        env.pop(k, None)
    else:
        env[k] = v
if res.get("robot_file"):
    env["ROBOT_FILE"] = res["robot_file"]
cmd = sys.argv[3]
T = int(sys.argv[4]) if len(sys.argv) > 4 else int(d["target"])
env.update(CMD=cmd, TARGET=str(T))
for k in ("TILT_JSON", "HEADING_IDX"):
    env.pop(k, None)
if cmd == "push":
    from pile_pick import shape_points, quat_rot
    texts = json.loads(str(d["texts"]))
    P = d["bodies"][0]
    wp = [shape_points(t) @ quat_rot(p[3:]).T + p[:3] for t, p in zip(texts, P)]
    me = wp[T]; c = (me.min(0) + me.max(0)) / 2
    oth = np.vstack([wp[j] for j in range(len(wp)) if j != T])
    L = float(sys.argv[5]) * 1e-3 if len(sys.argv) > 5 else 0.030
    best = None
    rel = me[:, :2] - c[:2]
    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
        u = np.array([math.cos(a), math.sin(a)])
        ext = float((rel @ -u).max())
        # swept footprint of the part from c to c+L*u, plus the pusher behind it (20 mm wide band, 25 mm long)
        sw = np.vstack([rel + c[:2] + u * L * s for s in np.linspace(0, 1, 7)])
        dmin = min(np.min(np.linalg.norm(oth[:, :2][:, None, :] - sw[None, ::4, :], axis=2)) if len(oth) else 1, 1.0)
        back = c[:2] - u * (ext + 0.014)
        perp = np.array([-u[1], u[0]])
        rb = oth[:, :2] - back
        band = (np.abs(rb @ perp) < 0.012) & (rb @ u > -0.012) & (rb @ u < 0.006 + ext) & (oth[:, 2] > 0.001)
        lowp = oth[band][:, 2].max() if band.any() else 0.0
        reach = float(np.linalg.norm(c[:2] + u * L))
        score = (dmin if lowp < 0.006 else -1.0)
        if best is None or score > best[0]:
            best = (score, a, u, dmin, lowp)
    g = c[:2] + best[2] * L
    env["GOAL"] = f"{g[0]:.5f},{g[1]:.5f}"
    print(json.dumps(dict(push_dir_deg=math.degrees(best[1]), clear_mm=best[3] * 1e3, pusher_band_max_z_mm=best[4] * 1e3, goal=env["GOAL"])), flush=True)
sys.exit(subprocess.run([sys.executable, "-u", str(HERE / "dense_run.py"), sys.argv[2]], env=env).returncode)
