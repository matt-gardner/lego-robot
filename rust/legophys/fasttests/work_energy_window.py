"""Exact work-energy accounting over a tick window (push_work_energy.py's checks, any world).

    acc = WorkEnergy(w)                 # once, before the window
    acc.pre(w); w.step(1); acc.post(w)  # per tick inside the window (ledger is switched on by pre())
    acc.report()                        # dict

Needs a substep-resolved ledger (PairImpulse.substep + body_velocities, helper/physics-a/ledger-substep) for exact
per-row work; untagged rows fall back to the tick-average velocity. Per tick, from ONE unfiltered ledger:
  system: dE = sum over parts of d(KE + PE);  W_arm = work of arm rows on parts;  check sum dE <= sum W_arm.
  static: per part, work of static-partner rows (table, rim, fixed env) <= 0.
  projection: W_proj = m g * pose_correction COM dz (reported; the gate fails positive W_proj with no moving partner).
  closure: per part dKE - sum(row work) - gravity work (exact => fp level).
Tolerances: n_terms * eps * sum|terms| (fp summation bounds), as in push_work_energy.py."""
import numpy as np
from lp_scene import quat_rot

G = 9.81
EPS = float(np.finfo(np.float64).eps)


class WorkEnergy:
    def __init__(self, w, substeps=True):
        # substeps=False: untagged rows at tick-average velocities (pick_regression's gate consumer; physics-a: the
        # substep-tagged arm-row work does not yet close in energy - a consumer/ledger defect under investigation).
        self.substeps = substeps
        mp = w.body_mass_properties()
        self.M = np.array([m["mass_kg"] for m in mp]); self.C = np.array([m["center_of_mass_m"] for m in mp])
        self.I = [np.asarray(m["tensor_kg_m2"]).reshape(3, 3) for m in mp]
        self.parts = [i for i in range(len(self.M)) if self.M[i] > 0]   # poses index; ledger body id = index + 1
        n = len(self.M)
        self.dE = 0.0; self.W_arm = 0.0; self.sys_abs = 0.0; self.sys_n = 0
        self.W_static = np.zeros(n); self.st_abs = np.zeros(n); self.st_n = np.zeros(n)
        self.W_proj = np.zeros(n); self.res_max = np.zeros(n); self.ticks = 0; self.untagged = 0; self.tagged = 0
        self.per_tick = []   # (time, dE, W_arm, max static part, its static work)
        self.W_static_sum = 0.0; self.W_pairs = 0.0; self.pairs_abs = 0.0; self.W_grav = 0.0
        self.ke_unexplained = 0.0; self.pe_change = 0.0; self.worst_res = (0.0,)
        self.on = False

    def _energies(self, w):
        P = np.asarray(w.poses()); V = np.asarray(w.velocities())
        out = {}
        for i in self.parts:
            R = np.asarray(quat_rot(P[i, 3:7])); v = V[i, :3]; om = V[i, 3:]
            com = P[i, :3] + R @ self.C[i]
            out[i] = (0.5 * self.M[i] * v @ v + 0.5 * om @ (R @ self.I[i] @ R.T) @ om, self.M[i] * G * com[2], v.copy(), om.copy())
        return out

    def pre(self, w):
        if not self.on:
            try:
                if self.substeps:
                    w.configure_impulse_ledger(True, substeps=True)
                else:
                    w.configure_impulse_ledger(True)
            except TypeError:   # wheels before substep ledger detail (e.g. fillet-servo b14e784)
                w.configure_impulse_ledger(True)
            self.on = True
        self.e0 = self._energies(w)

    def post(self, w):
        e0, e1 = self.e0, self._energies(w)
        led = w.impulse_ledger()["last_native_interval"] or {}
        dt = w.dt
        nsub = int(led.get("substeps", 1) or 1)
        sv = {}
        for x in led.get("body_velocities", []):
            sv[(x["body_id"], x["substep"], x["stage"])] = (np.asarray(x["velocity_world_mps"], float), np.asarray(x["spin_world_rad_s"], float))
        rows_work = {i: 0.0 for i in self.parts}
        W_arm = 0.0; st = {}; tick_abs = 0.0; tick_n = 0
        for r in led.get("pairs", []):
            for side in ("a", "b"):
                bid = r[side].get("body_id")
                if r[side].get("kind") != "pile" or bid is None or (bid - 1) not in rows_work:
                    continue
                i = bid - 1
                on_b = side == "b"
                other = r["a"] if on_b else r["b"]
                J = (1.0 if on_b else -1.0) * np.asarray(r["impulse_on_b_world_ns"], float)
                Mo = np.asarray(r["moment_on_b_about_reference_world_nms"] if on_b else r["moment_on_a_about_reference_world_nms"], float)
                s = r.get("substep")
                # Rows applied outside the solve (arm velocity stabilization in integrate) act between that
                # substep's pre_stabilize/post_stabilize velocities; solver rows between pre_solve/post_solve.
                w_lo, w_hi = ("pre_stabilize", "post_stabilize") if r.get("phase") == "stabilization" else ("pre_solve", "post_solve")
                if s is not None and (bid, s, w_lo) in sv:
                    (v0, w0), (v1, w1) = sv[(bid, s, w_lo)], sv[(bid, s, w_hi)]
                    vr, orr = (v0 + v1) / 2, (w0 + w1) / 2
                    self.tagged += 1
                else:
                    vr, orr = (e0[i][2] + e1[i][2]) / 2, (e0[i][3] + e1[i][3]) / 2
                    self.untagged += 1
                Wr = float(J @ vr + Mo @ orr); Wa = float(np.abs(J) @ np.abs(vr) + np.abs(Mo) @ np.abs(orr))
                rows_work[i] += Wr
                kind = other.get("kind")
                if kind == "arm":
                    W_arm += Wr; tick_abs += Wa; tick_n += 7
                elif kind == "static":
                    self.W_static[i] += Wr; self.st_abs[i] += Wa; self.st_n[i] += 7
                    st[i] = st.get(i, 0.0) + Wr
                    self.W_static_sum += Wr
                else:
                    self.W_pairs += Wr          # both sides of a part-part row land here: their sum is the row's net work
                    self.pairs_abs += Wa
        dE = 0.0
        pcs = {}
        for pc in led.get("pose_corrections", []):
            bid = pc["endpoint"].get("body_id")
            if bid is not None:
                pcs[bid - 1] = pcs.get(bid - 1, 0.0) + float(pc["com_translation_world_m"][2])
        for i in self.parts:
            dE += (e1[i][0] + e1[i][1]) - (e0[i][0] + e0[i][1])
            tick_abs += abs(e1[i][0]) + abs(e0[i][0]) + abs(e1[i][1]) + abs(e0[i][1]); tick_n += 4
            self.W_proj[i] += self.M[i] * G * pcs.get(i, 0.0)
            bid = i + 1
            if nsub > 1 and (bid, 0, "pre_gravity") in sv:
                hs = dt / nsub
                Wg = -self.M[i] * G * hs * sum((sv[(bid, k, "pre_gravity")][0][2] + sv[(bid, k, "pre_solve")][0][2]) / 2 for k in range(nsub))
            else:
                Wg = -self.M[i] * G * (e0[i][2][2] + e1[i][2][2]) / 2 * dt
            res = (e1[i][0] - e0[i][0]) - rows_work[i] - Wg
            self.W_grav += Wg
            self.ke_unexplained += res
            self.pe_change += e1[i][1] - e0[i][1]
            if abs(res) > self.worst_res[0]:
                self.worst_res = (abs(res), i, round(float(w.time), 6), res, rows_work[i], Wg, e1[i][0] - e0[i][0],
                                  e0[i][2].tolist(), e1[i][2].tolist())
            self.res_max[i] = max(self.res_max[i], abs(res))
        self.dE += dE; self.W_arm += W_arm; self.sys_abs += tick_abs; self.sys_n += tick_n; self.ticks += 1
        j = max(st, key=st.get) if st else None
        self.per_tick.append((round(float(w.time), 6), dE, W_arm, j, st.get(j, 0.0) if j is not None else 0.0))
        self.e0 = e1

    def report(self, names=None):
        tol_sys = self.sys_n * EPS * self.sys_abs
        tol_st = self.st_n * EPS * self.st_abs
        margin = self.W_static - tol_st
        j = int(margin.argmax())
        over = [(int(i), float(self.W_static[i] * 1e6), float(tol_st[i] * 1e6)) for i in np.nonzero(margin > 0)[0]]
        u = 1e6
        # dE = W_arm + W_static + W_pairs + W_proj + E_rest, with dKE = row work + gravity work exactly (closure).
        # E_rest = W_gravity + dPE - W_proj: a resting part's per-substep gravity kick does +m g^2 h^2 / 2 of work
        # (its velocity goes 0 -> -g h) that its support rows then remove (counted in W_static / W_pairs) while its
        # PE does not change - a discretisation bookkeeping term, ~N m g^2 h^2 / 2 per substep, not a pump.
        E_int = self.dE - self.W_arm - self.W_static_sum - self.W_pairs - float(self.W_proj.sum())
        return {"ticks": self.ticks, "dE_uJ": self.dE * u, "W_arm_uJ": self.W_arm * u, "system_excess_uJ": (self.dE - self.W_arm) * u,
                "system_tol_uJ": tol_sys * u, "system_ok": bool(self.dE - self.W_arm <= tol_sys),
                "decomposition_uJ": {"W_arm": self.W_arm * u, "W_static": self.W_static_sum * u, "W_part_part_net": self.W_pairs * u,
                                     "W_proj": float(self.W_proj.sum() * u), "E_rest_gravity_kick": E_int * u, "W_gravity": self.W_grav * u,
                                     "KE_unexplained_by_rows": self.ke_unexplained * u,
                                     "PE_integrator": (self.pe_change + self.W_grav - float(self.W_proj.sum())) * u},
                "worst_closure": [x * u if k in (0, 3, 4, 5, 6) else x for k, x in enumerate(self.worst_res)],
                "part_part_ok": bool(self.W_pairs <= 7 * EPS * self.pairs_abs * max(1, self.ticks)),
                "worst_static_part": j, "worst_static_work_uJ": float(self.W_static[j] * u), "worst_static_tol_uJ": float(tol_st[j] * u),
                "static_ok": bool(margin[j] <= 0), "static_over_tol": over,
                "W_proj_total_uJ": float(self.W_proj.sum() * u), "W_proj_max_part": int(self.W_proj.argmax()), "W_proj_max_uJ": float(self.W_proj.max() * u),
                "closure_residual_max_uJ": float(self.res_max.max() * u), "closure_residual_part": int(self.res_max.argmax()),
                "rows_tagged": self.tagged, "rows_untagged": self.untagged}
