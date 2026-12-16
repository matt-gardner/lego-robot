"""Re-apply the DEPENETRATION rule (SOLVER + t0 deepest overlap > 1 mm) to existing triage rows."""
import glob, json, os, sys
import legophys

T = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage"
for batch_dir in sys.argv[1:]:
    b = os.path.basename(batch_dir)
    for f in sorted(glob.glob(f"{T}/{b}-mid-*.jsonl") + glob.glob(f"{T}/{b}-end-*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("class") != "SOLVER":
                continue
            d = os.path.join(batch_dir, r["seed"])
            snap = glob.glob(d + "/failed_attempt_*/world.snapshot")[0] if r["tick"] == "end" else d + "/tick12000.snapshot"
            w = legophys.World.restore(open(snap, "rb").read())
            n = [p["name"] for p in w.body_mass_properties()]
            c = sorted(w.current_contacts(), key=lambda t: t[2])
            ov = max(-c[0][2], 0) * 1e3 if c else 0.0
            pair = [n[a - 1] if 0 < a <= len(n) else str(a) for a in c[0][:2]] if c else []
            mover_ov = max([-g * 1e3 for a, cc, g in c if r["body"] in (a, cc)] + [0.0])
            print(b, r["seed"], r["tick"], r["name"], "L %.3f RC %.3f" % (r["L"], r["RC"]),
                  "t0max %.3f %s mover_ov %.3f ->" % (ov, pair, mover_ov), "DEPENETRATION" if ov > 1.0 else "SOLVER")
