"""Total mechanical energy (KE incl. rotation + m g z) per tick from a snapshot. usage: energy1716.py SNAP N"""
import sys, numpy as np, legophys
w = legophys.World.restore(open(sys.argv[1], "rb").read()); N = int(sys.argv[2])
mp = w.body_mass_properties(); M = np.array([m["mass_kg"] for m in mp])
def E():
    V = np.asarray(w.velocities()); P = np.asarray(w.poses())
    ke = 0.5 * float((M * (V[:, :3] ** 2).sum(1)).sum())
    pe = float((M * 9.81 * P[:, 2]).sum())
    return ke, pe
ke0, pe0 = E(); peak = (0, 0); emax = ke0 + pe0
for k in range(N):
    w.step(1); ke, pe = E()
    if ke > peak[0]: peak = (ke, w.time)
    emax = max(emax, ke + pe)
print(f"start KE {ke0*1e3:.3f} mJ  E {(ke0+pe0)*1e3:.3f} mJ | peak KE {peak[0]*1e3:.3f} mJ at t {peak[1]:.3f} | max E rise {(emax-ke0-pe0)*1e3:+.3f} mJ | final E change {(ke+pe-ke0-pe0)*1e3:+.3f} mJ")
