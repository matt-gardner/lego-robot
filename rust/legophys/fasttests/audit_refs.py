"""Audit every stored Rapier reference (coulomb_ref.json) against a fresh oracle run that uses the scene's OWN
construction, duration and metric. Writes audit_refs.jsonl rows:
  {scene, kind, old_mm, new_mm, params{duration_s, ticks, dt, geom_tol, friction_model, metric, script, commit}}
kind: whole_pile (states/*.json cold rebuild, mover motion in the 2nd of 2 s; same as _v26_pile_scene and the
triage scenes) or live (the scene's own live-oracle path with FASTTESTS_ORACLE_EXTRA=coulomb; value read from the
scene's details).
usage: python audit_refs.py OUT.jsonl [-j 4]"""
import json, os, subprocess, sys, inspect
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def commit():
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "?"


def whole_pile(state, body):
    import numpy as np
    import oracles, oracle_geom
    from lp_scene import Scene, DT
    st = json.load(open(os.path.join(HERE, "states", state)))
    sc = Scene()
    for x in st["bodies"]:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    fr = oracles.rapier_run(sc, int(2.0 / DT), fixed=(), record_every=25,
                            velocities=[x.get("vel", [0.0] * 6) for x in st["bodies"]], extra={"friction_model": "coulomb"})
    X = np.array([[b[:3] for b in f["bodies"]] for f in fr]); h = len(X) // 2
    mv = np.linalg.norm(X[h:] - X[h], axis=2).max(0) * 1e3
    return float(mv[body - 1]), {"duration_s": 2.0, "ticks": int(2.0 / DT), "dt": DT, "geom_tol": oracle_geom.TOL,
                                 "friction_model": "coulomb", "metric": "mover motion in 2nd second, whole pile cold",
                                 "script": "audit_refs.py:whole_pile", "state": state, "body": body}


def live(name):
    os.environ["FASTTESTS_ORACLE_EXTRA"] = json.dumps({"friction_model": "coulomb"})
    import scenes, oracle_geom
    fn = scenes.SCENES[name][0]
    r = fn()
    d = r.get("details", {})
    v = d.get("rapier_target_mm", d.get("rapier_mm"))
    return (None if v is None else float(v)), {"geom_tol": oracle_geom.TOL, "friction_model": "coulomb (FASTTESTS_ORACLE_EXTRA)",
                                               "metric": r.get("unit"), "script": "audit_refs.py:live -> scene's own oracle path",
                                               "legophys_metric": r.get("metric")}


def classify():
    import scenes
    ref = json.load(open(os.path.join(HERE, "coulomb_ref.json")))
    jobs = []
    for name, old in ref.items():
        if name not in scenes.SCENES:
            jobs.append((name, "missing", old, None)); continue
        fn = scenes.SCENES[name][0]
        inner = (fn.__defaults__ or (fn,))[0] if fn.__defaults__ else fn
        cv = dict(inspect.getclosurevars(inner).nonlocals)
        if inner.__defaults__:
            cv.update(zip(inner.__code__.co_varnames[:inner.__code__.co_argcount][-len(inner.__defaults__):],
                          inner.__defaults__))
        if "state" in cv and "body" in cv:
            jobs.append((name, "whole_pile", old, (cv["state"], cv["body"])))
        elif "c" in cv and isinstance(cv["c"], dict) and "state" in cv["c"]:
            jobs.append((name, "whole_pile", old, (cv["c"]["state"], cv["c"]["body"])))
        else:
            jobs.append((name, "live", old, None))
    return jobs


def run(job):
    name, kind, old, arg = job
    try:
        if kind == "whole_pile":
            new, params = whole_pile(*arg)
        elif kind == "live":
            new, params = live(name)
        else:
            new, params = None, {}
    except Exception as e:
        new, params = None, {"error": repr(e)[:200]}
    params["commit"] = COMMIT
    return {"scene": name, "kind": kind, "old_mm": old, "new_mm": new, "params": params}


COMMIT = commit()
if __name__ == "__main__":
    out = sys.argv[1]
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 4
    jobs = classify()
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["scene"] for l in open(out)}
    jobs = [x for x in jobs if x[0] not in done]
    print(len(jobs), "to audit", flush=True)
    with ProcessPoolExecutor(j) as ex, open(out, "a") as f:
        for row in ex.map(run, jobs):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row["scene"], row["kind"], row["old_mm"], row["new_mm"], flush=True)
