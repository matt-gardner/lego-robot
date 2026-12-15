"""Run many single-attempt pile generations in parallel (one process per seed).

Each seed writes to <output>/seed_<S>/ with the unchanged builder and gates,
so results are identical to running seeds one by one; only wall time drops.
Usage: run_piles_parallel.py --python PY --workers N --seeds A:B -- <builder args without --seed/--output/--piles/--max-attempts>
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--python", required=True)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seeds", required=True, help="start:stop")
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
rest = [x for x in a.rest if x != "--"]
builder = str(Path(__file__).with_name("build_large_catalog_piles.py"))
lo, hi = map(int, a.seeds.split(":"))
a.output.mkdir(parents=True, exist_ok=True)


def one(seed):
    d = a.output / f"seed_{seed:05d}"
    t0 = time.time()
    p = subprocess.run([a.python, builder, "--seed", str(seed), "--output", str(d), "--piles", "1",
                        "--max-attempts", "1", *rest], capture_output=True, text=True)
    rows = [json.loads(l) for l in (d / "attempts.jsonl").read_text().splitlines()] if (d / "attempts.jsonl").exists() else []
    r = {"seed": seed, "returncode": p.returncode, "wall_s": time.time() - t0, "rows": rows,
         "stderr_tail": p.stderr[-400:] if p.returncode else ""}
    print(json.dumps({"seed": seed, "passed": bool(rows and rows[-1].get("passed")), "rc": p.returncode,
                      "wall_s": round(r["wall_s"], 1)}), flush=True)
    return r


t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    results = list(ex.map(one, range(lo, hi)))
summary = {"seeds": [lo, hi], "workers": a.workers, "wall_s": time.time() - t0,
           "passed": sum(1 for r in results if r["rows"] and r["rows"][-1].get("passed")),
           "attempts": len(results), "results": results}
(a.output / f"parallel-summary-{lo}-{hi}.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("seeds", "workers", "wall_s", "passed", "attempts")}))
