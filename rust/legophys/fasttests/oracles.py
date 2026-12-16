"""Static/analytic oracles.

wedge_lp_2d: minimum friction-cone fraction for a body held by point contacts in a plane
(exact 2D Coulomb cone, bisection over the fraction with an LP feasibility check).
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.optimize import linprog


def _feasible(contacts, weight, com, k):
    # unknowns per contact: N>=0, F free. Equilibrium: sum N n + F t + W = 0 ; torque about com.
    n_c = len(contacts)
    A_eq = np.zeros((3, 2 * n_c))
    b_eq = np.array([-weight[0], -weight[1], 0.0])
    A_ub, b_ub = [], []
    for i, (p, n, mu) in enumerate(contacts):
        n = np.asarray(n, float) / np.linalg.norm(n)
        t = np.array([-n[1], n[0]])
        r = np.asarray(p, float) - com
        A_eq[0:2, 2 * i] = n
        A_eq[0:2, 2 * i + 1] = t
        A_eq[2, 2 * i] = r[0] * n[1] - r[1] * n[0]
        A_eq[2, 2 * i + 1] = r[0] * t[1] - r[1] * t[0]
        row = np.zeros(2 * n_c); row[2 * i + 1] = 1; row[2 * i] = -k * mu; A_ub.append(row); b_ub.append(0)
        row = np.zeros(2 * n_c); row[2 * i + 1] = -1; row[2 * i] = -k * mu; A_ub.append(row); b_ub.append(0)
    bounds = []
    for _ in contacts:
        bounds += [(0, None), (None, None)]
    res = linprog(np.zeros(2 * n_c), A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                  method="highs")
    return res.status == 0


def rapier_binary():
    import os
    return os.environ.get("FASTTESTS_RAPIER",
                          os.path.expanduser("~/.cache/ft/oracle-target/release/fasttests-oracle-rapier"))


def rapier_run(scene, steps, *, fixed=(0,), record_every=None, dt=0.002, iterations=None, extra=None, velocities=None,
               kinematic=None):
    """Run a lp_scene.Scene in the test-only Rapier reference. Returns frames[k]['bodies'][i] =
    [x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz]. `velocities[i]` = [vx,vy,vz,wx,wy,wz] (world, SI) or None.
    `kinematic` = {i: [[x,y,z,qw,qx,qy,qz] per tick]}: body i follows that pose path (position-based kinematic)."""
    import json
    import subprocess
    bodies = [{"manifest": json.loads(m), "xyz": x, "wxyz": q, "fixed": i in fixed}
              for i, (m, x, q) in enumerate(scene.items)]
    for i, path in (kinematic or {}).items():
        bodies[i]["kinematic_path"] = [list(map(float, p)) for p in path]
        bodies[i]["fixed"] = False
    import oracle_geom
    max_dev = 0.0
    for b in bodies:
        b["manifest"]["shapes"], dev = oracle_geom.convert(b["manifest"]["shapes"])
        max_dev = max(max_dev, dev)
    rapier_run.last_max_deviation_m = max_dev
    for i, v in enumerate(velocities or []):
        if v is not None and i not in fixed:
            bodies[i]["linvel"], bodies[i]["angvel"] = list(v[:3]), list(v[3:6])
    spec = {"dt": dt, "steps": steps, "record_every": record_every or steps,
            "table": {"half": [0.4, 0.4, 0.01], "center": [0, 0, -0.013], "friction": 1.0}, "bodies": bodies}
    if iterations:
        spec["solver_iterations"] = iterations
    spec.update(extra or {})
    if os.environ.get("FASTTESTS_ORACLE_EXTRA"):
        spec.update(json.loads(os.environ["FASTTESTS_ORACLE_EXTRA"]))
    out = subprocess.run([rapier_binary()], input=json.dumps(spec), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["frames"]


def wedge_lp_2d(contacts, weight, com, hi=4.0):
    """Smallest cone fraction k such that a static solution exists (inf if none up to hi)."""
    if not _feasible(contacts, weight, com, hi):
        return float("inf")
    lo = 0.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if _feasible(contacts, weight, com, mid):
            hi = mid
        else:
            lo = mid
    return hi
