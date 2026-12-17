"""Run every fasttests scene tagged 'arm' (or the listed names), each in its own subprocess, on the wheel in PYTHONPATH.
usage: run_arm_scenes.py FASTTESTS_DIR OUT.json [name ...]
Records the full result dict (passed, metric, limit, unit, details) and wall time per scene."""
import json, os, subprocess, sys, time
ft, out = sys.argv[1], sys.argv[2]
names = sys.argv[3:]
if not names:
    code = "import sys,json; sys.path.insert(0,'.'); import scenes; print(json.dumps([k for k,(f,t) in scenes.SCENES.items() if 'arm' in t]))"
    names = json.loads(subprocess.run([sys.executable, "-c", code], cwd=ft, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
res = {}
for nm in names:
    code = ("import sys,json; sys.path.insert(0,'.'); import scenes; r=scenes.SCENES[%r][0](); "
            "print('RESULT'+json.dumps(r, default=lambda o: getattr(o,'tolist',lambda:str(o))()))" % nm)
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", code], cwd=ft, capture_output=True, text=True, timeout=3000)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
    r = json.loads(line[-1][6:]) if line else {"error": (p.stderr or p.stdout)[-800:]}
    r["wall_s"] = round(time.time() - t0, 1)
    res[nm] = r
    print(nm, r.get("passed"), r.get("metric"), r.get("limit"), r["wall_s"], "s", (r.get("error") or "")[:200], flush=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
print("wrote", out)
