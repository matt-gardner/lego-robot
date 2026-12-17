"""Stale warm normal check: does the generation (warm) solve hold bodies with
row normals that a cold rebuild at the same poses does not produce?
usage: warm_normal_check.py STATE.json WORLD.snapshot [BODY,BODY,...]
  STATE.json      fasttests re-judge state (same body order as the snapshot)
  WORLD.snapshot  the pile's generation snapshot (pile_0001/world.snapshot)
  BODIES          1-based ids to inspect (default: every body)
Both worlds take ONE step with the impulse ledger on. For each loaded warm row
(|J| > 1e-3 uNs) on the bodies, the angle to the closest cold row normal of the
same pair (or 'no cold pair'). Rows > 1 deg (parry's coherence angle) are
STALE. Per body: the share of its warm support carried by stale rows, and the
aggregate |Jt|/Jn of its warm impulse about the cold normals' load-weighted
mean (> mu=0.5 => warm hold is outside the true friction cone).
Verdict line per body: STALE-HOLD / clean."""
import json, os, sys
import numpy as np
import legophys as l
sys.path.insert(0, os.environ.get("FASTTESTS", "/workspace/wt-suite/rust/legophys/fasttests"))
from lp_scene import Scene
from frozen import apply_static_boxes

st = json.load(open(sys.argv[1]))
warm = l.World.restore(open(sys.argv[2], "rb").read())
names = ["table"] + [b["name"] for b in st["bodies"]]
nb = len(st["bodies"])
assert len(np.asarray(warm.poses())) == nb, "snapshot/state body count differ"
X = np.asarray(warm.poses())[:, :3]
Xs = np.array([b["pose_xyz_wxyz"][:3] for b in st["bodies"]])
assert np.abs(X - Xs).max() < 1e-6, "snapshot poses differ from state (wrong pairing?)"
bodies = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(1, nb + 1))
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
cold = sc.build(); apply_static_boxes(cold, st)


def rows(w, bid):
    w.configure_impulse_ledger(); w.step(1)
    iv = w.impulse_ledger(body_id=bid)["last_native_interval"]
    out = []
    for p in iv["pairs"]:
        a, b = p["a"].get("body_id"), p["b"].get("body_id")
        if bid not in (a, b) or p["producer"] == "pile_rolling_resistance":
            continue
        s = 1 if b == bid else -1
        out.append((a if b == bid else b, s * np.array(p["normal_world"]), s * np.array(p["impulse_on_b_world_ns"]) * 1e6))
    return out


# One step each, then read per body (ledger filtering is per call; re-step is
# not allowed, so record all bodies from the same interval).
warm.configure_impulse_ledger(); warm.step(1)
cold.configure_impulse_ledger(); cold.step(1)


def collect(w, bid):
    iv = w.impulse_ledger(body_id=bid)["last_native_interval"]
    out = []
    for p in iv["pairs"]:
        a, b = p["a"].get("body_id"), p["b"].get("body_id")
        if bid not in (a, b) or p["producer"] == "pile_rolling_resistance":
            continue
        s = 1 if b == bid else -1
        out.append((a if b == bid else b, s * np.array(p["normal_world"]), s * np.array(p["impulse_on_b_world_ns"]) * 1e6))
    return out


mu = 0.5
for bid in bodies:
    W = collect(warm, bid); C = collect(cold, bid)
    loaded = [r for r in W if np.linalg.norm(r[2]) > 1e-3]
    if not loaded:
        continue
    stale_load = tot_load = 0.
    stale = []
    for o, n, J in loaded:
        cn = [cn for co, cn, _ in C if co == o]
        jn = max(J @ n, 0.)
        tot_load += jn
        if not cn:
            stale.append((o, "no cold pair", round(jn, 3))); stale_load += jn
            continue
        ang = min(np.degrees(np.arccos(np.clip(n @ c, -1, 1))) for c in cn)
        if ang > 1.0:
            stale.append((o, round(float(ang), 2), round(jn, 3))); stale_load += jn
    if not stale:
        continue
    # Aggregate warm impulse vs the cold load-weighted normal per partner.
    agg = []
    stale_partners = {s[0] for s in stale}
    for o in sorted(stale_partners, key=lambda x: -1 if x is None else x):
        Jw = sum(r[2] for r in loaded if r[0] == o)
        cw = [(cn, max(Jc @ cn, 0.)) for co, cn, Jc in C if co == o]
        if not cw:
            continue
        cn = sum(c * max(w_, 1e-12) for c, w_ in cw); cn /= np.linalg.norm(cn)
        jn = Jw @ cn; jt = np.linalg.norm(Jw - jn * cn)
        agg.append((o, names[o] if o is not None else "static", round(float(jt / max(jn, 1e-12)), 3)))
    worst = max((a[2] for a in agg), default=0.)
    verdict = "STALE-HOLD" if worst > mu * (1 + 1e-6) else "stale rows, within cone"
    print(f"body {bid} {names[bid]}: {verdict}; stale share {stale_load / max(tot_load, 1e-12):.2f}; stale rows (partner, angle deg, Jn uNs) {stale[:6]}; |Jt|/Jn about cold normal per partner {agg}")
print("done")
