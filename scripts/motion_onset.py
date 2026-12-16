"""Motion onset for selected piles: continue each end snapshot on the RUNNING build for SECONDS with 30 fps poses
(same frame grid as post_accept_gate.py path mode), compute per-body sliding 1 s window translation/rotation path,
and report the start time of the first window over each threshold (any body), with the part.
usage: motion_onset.py RUN OUT SECONDS PATH_MM ROT_RAD WORKERS seed_dir_rel [...]   (rel = batch_x/seed_y/pile_0001)
Writes OUT/onset.jsonl; never writes inside RUN."""
import json, sys
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import legophys, legophys._native, hashlib

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SECONDS, PATH_M, ROT = float(sys.argv[3]), float(sys.argv[4]) * 1e-3, float(sys.argv[5])
W, PILES = int(sys.argv[6]), sys.argv[7:]
FPS, K = 30, 30  # 30 fps, 1 s window = 30 frame intervals
native = hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()


def one(rel):
    d = RUN / rel
    plan = json.loads((d / "pile.json").read_text())["plan"]
    w = legophys.World.restore((d / "world.snapshot").read_bytes())
    ticks = sorted({round(k / FPS / w.dt) for k in range(1, int(SECONDS * FPS) + 1)})
    P = [np.asarray(w.poses())]; t = 0
    for e in ticks:
        w.step(e - t); t = e; P.append(np.asarray(w.poses()))
    P = np.asarray(P)
    dtr = np.linalg.norm(np.diff(P[:, :, :3], axis=0), axis=2)
    drot = 2 * np.arccos(np.clip(np.abs((P[1:, :, 3:] * P[:-1, :, 3:]).sum(2)), 0, 1))
    def windows(seg):
        c = np.vstack([np.zeros(seg.shape[1]), np.cumsum(seg, 0)])
        return c[K:] - c[:-K]  # (n_windows, bodies); window i covers frames i..i+K -> starts at i/FPS s
    wp, wr = windows(dtr), windows(drot)
    def onset(win, thr, scale):
        hit = np.argwhere(win > thr)
        if not len(hit):
            return None
        i, j = hit[np.argmin(hit[:, 0])]
        return {"t_start_s": round(i / FPS, 3), "part": plan[j]["part_id"], "index": int(j), "value": float(win[i, j] * scale)}
    return {"pile": rel, "native": native[:12], "seconds": SECONDS,
            "max_window_path_mm": float(wp.max() * 1e3), "max_window_rot_rad": float(wr.max()),
            "path_onset": onset(wp, PATH_M, 1e3), "rot_onset": onset(wr, ROT, 1.),  # values in mm / rad
            "path_thr_mm": PATH_M * 1e3, "rot_thr_rad": ROT}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(W) as pool:
        rows = list(pool.imap(one, PILES))
    (OUT / "onset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        print(json.dumps(r))
