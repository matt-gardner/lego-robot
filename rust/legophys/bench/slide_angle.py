"""slide_angle.py TRACE ...: angle between the table's friction on the sliding target and the direction against its motion"""
import sys, numpy as np
for f in sys.argv[1:]:
    d = np.load(f, allow_pickle=True); k = int(d['target']); F = d['force']; n = len(F)
    p = d['poses'][:n, k]
    v = np.zeros((n, 3)); v[1:] = np.diff(p[:, :3], axis=0) / .002
    q = p[:, 3:]; w, x, y, z = q.T; yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))); rate = np.zeros(n); rate[1:] = np.diff(yaw) / .002
    N, T = F[:, 2, 2], F[:, 2, 3:5]; speed = np.linalg.norm(v[:, :2], axis=1); t = np.linalg.norm(T, axis=1)
    # Sliding without turning: every point of the piece moves alike (within 2 mm/s at 15 mm from its middle).
    ok = (speed > .010) & (np.abs(rate) * .015 < .1 * speed) & (N > .05) & (np.abs(v[:, 2]) < .003)
    a = np.degrees(np.arctan2(T[:, 0] * -v[:, 1] - T[:, 1] * -v[:, 0], (T * -v[:, :2]).sum(1)))[ok]
    if ok.sum() < 20: print(f, 'too few ticks', ok.sum()); continue
    print(f"{f.split('/')[-1]:18s} {ok.sum():5d} ticks | friction/load {np.median(t[ok] / N[ok]):.3f} | off by (deg, signed) median {np.median(a):6.1f} 10% {np.quantile(a, .1):6.1f} 90% {np.quantile(a, .9):6.1f} | |angle| median {np.median(abs(a)):5.1f}, over 10 deg in {(abs(a) > 10).mean():.0%}")
