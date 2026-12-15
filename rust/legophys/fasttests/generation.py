"""Generation scenes: run the REAL pile generator (scripts/build_large_catalog_piles.py, unchanged) for one
small pile from scratch on the wheel under test, then the unchanged hard_motion check.
Gate = generator 'passed' (finite, settled, no part below table, on table region, deepest overlap <= 1 mm)
AND not hard_motion. Run as a scene via scenes.py (tag 'generation')."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
GEN = os.path.join(REPO, "scripts", "build_large_catalog_piles.py")
LIST = "/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v22.json"
HM = "/mnt/dockyard/lego-robot-data/outputs/legophys-0.6.6-release/hard_motion.py"


def generate(seed, parts, settle_s, timeout=600):
    out = tempfile.mkdtemp(prefix=f"ftgen-s{seed}-")
    t0 = time.time()
    cmd = [sys.executable, GEN, "--eligible", LIST, "--output", out, "--piles", "1", "--max-attempts", "1",
           "--min-parts", str(parts), "--max-parts", str(parts), "--seed", str(seed), "--settle-s", str(settle_s),
           "--engine-override", "--status", "fasttests generation scene"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO)
    wall = time.time() - t0
    rows = [json.loads(l) for l in open(os.path.join(out, "attempts.jsonl"))] if os.path.exists(
        os.path.join(out, "attempts.jsonl")) else []
    if not rows:
        return {"error": p.stderr[-800:], "wall_s": wall, "dir": out}
    r = rows[-1]
    d = os.path.join(out, r.get("pile", "")) if r.get("pile") else None
    res = {"generator_passed": bool(r.get("passed")), "checks": r.get("checks"), "deepest_overlap_mm": r.get("deepest_overlap_mm"),
           "simulated_s": r.get("simulated_s"), "wall_s": wall, "dir": out, "error": r.get("error")}
    if d and os.path.isdir(d):
        spec = importlib.util.spec_from_file_location("hard_motion", HM)
        hm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hm)
        m = hm.check_attempt(__import__("pathlib").Path(d))
        res.update(hard_motion=bool(m["hard"]), hard_lin=m["lin"], hard_ang=m["ang"])
        try:
            s = json.load(open(os.path.join(d, "pile.json"))).get("settlement") or {}
            res["settle_worst_path_mm"] = float(s.get("worst_path_m", float("nan"))) * 1e3
        except Exception:
            pass
    res["passed"] = bool(res["generator_passed"] and not res.get("hard_motion", False) and not res.get("error"))
    return res


if __name__ == "__main__":
    print(json.dumps(generate(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))))
