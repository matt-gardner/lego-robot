"""Generation pass-rate sweep. usage: gen_sweep.py WHEELDIR OUT.jsonl SEED0 SEED1 [jobs]"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
FT = "/workspace/wt-ft-suite3/rust/legophys/fasttests"
wd, out, s0, s1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
code = ("import generation,json,sys,shutil;r=generation.generate(int(sys.argv[1]),30,10.0);"
        "keep=not r.get('passed');print(json.dumps({k:r.get(k) for k in "
        "('passed','checks','hard_motion','deepest_overlap_mm','settle_worst_path_mm','error','dir')}))")
def run(s):
    env = dict(os.environ, PYTHONPATH=wd)
    p = subprocess.run([sys.executable, "-c", code, str(s)], cwd=FT, env=env, capture_output=True, text=True)
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        r = {"passed": False, "error": p.stderr[-400:]}
    r["seed"] = s
    return r
with ThreadPoolExecutor(jobs) as ex, open(out, "w") as f:
    for r in ex.map(run, range(s0, s1 + 1)):
        f.write(json.dumps(r) + "\n"); f.flush()
        print(r["seed"], r["passed"], [k for k, v in (r.get("checks") or {}).items() if not v], r.get("hard_motion"), flush=True)
