"""Step on from saved pressed states: rt.py WHEEL FOLDER TICKS COUNT [K=V ...]
Prints ms per tick (processor time) and what the world does: fastest piece, overlap, hand force, drift of joints."""
import glob, os, sys, time
sys.path.insert(0, '/workspace/lego-robot/rust/legophys/bench')
sys.path.insert(0, sys.argv[1])
from one_tick import SETTINGS
os.environ.update(SETTINGS | dict(s.split('=', 1) for s in sys.argv[5:]))
import legophys
import numpy as np

ticks, count = int(sys.argv[3]), int(sys.argv[4])
files = sorted(glob.glob(sys.argv[2] + '/*.state'))
files = [files[i] for i in np.linspace(0, len(files) - 1, min(count, len(files))).round().astype(int)]
rows = []
drag = float(os.environ.get('DRAG', 0))  # rad/s of the base joint while pressing
for f in files:
    w = legophys.World.restore(open(f, 'rb').read())
    q0, p0 = np.asarray(w.joints()), np.asarray(w.poses())
    goal = q0.copy()
    if drag:  # Hold the shoulder a little below where it is, so that the hand presses on.
        goal[1] += float(os.environ.get('PUSH', 0.05))
    w.step(1)
    fast, took, press = [], [], []
    for k in range(ticks):
        if drag:
            goal[0] = q0[0] + drag * .002 * k
            w.control(list(goal))
        t = time.thread_time()
        w.step(1)
        took.append(time.thread_time() - t)
        fast.append(np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max() * 1e3)
        press.append(w.jaw_balance()[7])
    p1 = np.asarray(w.poses())
    rows.append((np.mean(took) * 1e3, np.quantile(took, .9) * 1e3, np.median(fast), max(fast), np.median(press), w.arm_depth() * 1e3,
                 np.abs(np.asarray(w.joints()) - q0).max() * 1e3, np.linalg.norm(p1[:, :3] - p0[:, :3], axis=1).max() * 1e3, (np.linalg.norm(p1[:, :3] - p0[:, :3], axis=1) > .001).sum()))
    print(os.path.basename(f)[:15], ' '.join(f'{x:9.3f}' for x in rows[-1]), flush=True)
print('ms, 90%, fastest mm/s median, max, jaw N, arm overlap ever mm, joint drift mrad, piece moved mm')
print('median         ', ' '.join(f'{x:9.3f}' for x in np.median(rows, 0)))
