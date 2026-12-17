"""Squeeze replay on the ramped push_pile fixture (run from fasttests dir). Same wheel for export and replay only.
usage:
  squeeze_replay.py export T SNAP.bin                 replay the fixture (current env) to tick T and save World.save() bytes
  squeeze_replay.py replay SNAP.bin T N A-B[,C-D...]  restore at tick T, continue the schedule N ticks; per tick: peak horizontal
                                                       part speed and sum of normal impulse (lambda) of each listed engine pair
Env flags are read by the engine in this process, so run each arm (e.g. LEGOPHYS_SQUEEZE_MINNORM=1) as its own replay process."""
import hashlib, json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
ramp = fx["ramp"]
native = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
def controls():
    """Yields the goal to command before each tick (1-based tick index), exactly as the ramp scene does."""
    tick, prev = 0, None
    for i, (g, ticks) in enumerate(fx["schedule"]):
        g = np.asarray(g, float)
        ramped = i >= ramp["from_segment"]
        for k in range(1, ticks + 1):
            tick += 1
            if i == 0:
                yield tick, (g if k == 1 else None)
            elif ramped and k <= ramp["ticks"]:
                yield tick, prev + (g - prev) * (k / ramp["ticks"])
            elif k == 1 or (ramped and k == ramp["ticks"] + 1):
                yield tick, g
            else:
                yield tick, None
        prev = g
mode = sys.argv[1]
if mode == "export":
    T, out = int(sys.argv[2]), sys.argv[3]
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    for p in fx["parts"]:
        w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
    for tick, g in controls():
        if g is not None:
            w.control(list(map(float, g)))
        w.step(1)
        if tick == T:
            break
    open(out, "wb").write(bytes(w.save()))
    json.dump({"tick": T, "native": native, "env": {k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")}},
              open(out + ".json", "w"))
    print("saved", out, "at tick", T, "native", native)
else:
    snap, T, N = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    meta = json.load(open(snap + ".json"))
    assert meta["native"] == native, f"snapshot from native {meta['native']}, this wheel is {native}: no cross-load"
    pairs = [tuple(sorted(map(int, s.split("-")))) for s in sys.argv[5].split(",")]
    w = legophys.World.restore(open(snap, "rb").read())
    w.configure_impulse_ledger(True)
    ids = list(range(len(fx["parts"])))
    names = [p["manifest"]["part_id"] for p in fx["parts"]]
    flags = {k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")}
    print(f"replay from tick {T} for {N}, native {native}, env {flags}")
    vmax, who, when = 0.0, None, None
    last_g = None
    for tick, g in controls():
        if tick <= T:
            if g is not None:
                last_g = g
            continue
        if g is not None:
            last_g = g
        if last_g is not None:
            w.control(list(map(float, last_g)))
        w.step(1)
        v = np.asarray(w.velocities())[:, :2]; s = np.linalg.norm(v, axis=1)
        j = int(s.argmax())
        if s[j] > vmax:
            vmax, who, when = float(s[j]), (j + 1, names[j]), tick
        L = w.impulse_ledger()["last_native_interval"]
        lam = {p: 0.0 for p in pairs}
        for r in L.get("pairs", []):
            key = tuple(sorted((r["a"].get("body_id") or 0, r["b"].get("body_id") or 0)))
            if key in lam and r["phase"] == "solver_final":
                lam[key] += float(np.linalg.norm(r["normal_impulse_on_b_world_ns"]))
        if (tick - T) % 5 == 0 or (tick - T) <= 3 or s[j] > 0.2:
            print(f"tick {tick} max|vh| {s[j]:.4f} m/s (b{j+1} {names[j]}) " + " ".join(f"sum_lambda{p[0]}-{p[1]} {lam[p]:.3e}" for p in pairs))
        if tick >= T + N:
            break
    print(f"PEAK {vmax:.4f} m/s body {who} at tick {when}")
