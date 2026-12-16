"""Trace held-brick <-> support rows during the arm stack place (grasp_stress --stack ...).
Wraps World.step; prints, while the support moves, pair rows (world normals) + arm contacts.
usage (repo root): PYTHONPATH=<pkg> python stack_trace.py T0 T1 -- <grasp_stress_main args>"""
import json, sys, runpy
import numpy as np
t0, t1 = float(sys.argv[1]), float(sys.argv[2])
args = sys.argv[sys.argv.index("--") + 1:]
import legophys
import legophys.robot_file as rf


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


Real = legophys.World


class Proxy:
    def __init__(self, w):
        object.__setattr__(self, "_w", w)

    def step(self, n=1):
        w = self._w
        for _ in range(n):
            w.step(1)
            t = w.time
            if not (t0 <= t <= t1):
                continue
            P = np.array(w.poses()); V = np.array(w.velocities())
            if len(P) < 2:
                continue
            sp = [float(np.linalg.norm(V[i, :3])) for i in range(len(P))]
            k = round(t / w.dt)
            if k % 20 and max(sp[:2]) < 0.005:
                continue
            rows = [r for r in w.cached_pile_contact_geometry() if set(r["pair"]) == {1, 2} and r["solver_eligible"]]
            out = []
            for r in rows:
                b1 = r["pair"][0] - 1
                n = qrot(P[b1, 3:7]) @ np.array(r["normal_body1"]) if b1 >= 0 else np.array(r["normal_body1"])
                J = np.array(r.get("solver_impulse_world_ns") or [0, 0, 0])
                if np.linalg.norm(J) > 1e-7:
                    out.append((tuple(r["subshapes"]), round(r["signed_gap_m"] * 1e6, 1), np.round(n, 2).tolist(), np.round(J * 1e3, 3).tolist()))
            out.sort(key=lambda x: -np.linalg.norm(x[3]))
            def sums(pair):
                N = np.zeros(3)
                for r in w.cached_pile_contact_geometry():
                    if set(r["pair"]) == pair and r["solver_eligible"]:
                        N += np.array(r.get("solver_impulse_world_ns") or [0, 0, 0])
                return np.round(N * 1e3, 3).tolist()
            out = [("SUM top->sup", sums({1, 2}), "SUM table-sup", sums({0, 2}))] + out
            print(f"t {t:.4f} speeds m/s {np.round(sp, 4).tolist()} z_mm {np.round(P[:, 2] * 1e3, 3).tolist()} x_mm {np.round(P[:, 0] * 1e3, 3).tolist()}"
                  f" arm {[(a, b, round(d * 1e6, 1)) for a, b, d in w.current_arm_contacts()][:6]} rows(top J mNs) {out[:5]}", flush=True)

    def __getattr__(self, k):
        return getattr(self._w, k)

    def __setattr__(self, k, v):
        setattr(self._w, k, v)


class W:
    @staticmethod
    def from_compiled(xml, desc):
        return Proxy(Real.from_compiled(xml, desc))

    def __getattr__(self, k):
        return getattr(Real, k)


W.from_catalog_part = staticmethod(Real.from_catalog_part)
rf.World = W
sys.argv = ["grasp_stress_main.py"] + args
runpy.run_path("rust/legophys/grasp/grasp_stress_main.py", run_name="__main__")
