"""Lego-scale Rapier manifold rows for one pair of a whole-pile state (first ticks), to compare with legophys.
usage (fasttests dir, ft venv): python rapier_state_pair.py STATE A B [ticks]   (A, B: legophys body indices, 1-based)"""
import sys, os, json, subprocess
sys.path.insert(0, os.getcwd())
from scenes import load_state, HERE
import oracles

st = load_state(os.path.join(HERE, "states", sys.argv[1]))
a, b = int(sys.argv[2]), int(sys.argv[3])
ticks = int(sys.argv[4]) if len(sys.argv) > 4 else 2
bodies = [{"manifest": json.load(open(bb["manifest_path"])), "xyz": bb["pose_xyz_wxyz"][:3],
           "wxyz": bb["pose_xyz_wxyz"][3:], "fixed": False} for bb in st["bodies"]]
import oracle_geom
for bd in bodies:
    bd["manifest"]["shapes"], _ = oracle_geom.convert(bd["manifest"]["shapes"])
spec = {"dt": 0.002, "steps": ticks, "record_every": ticks,
        "table": {"half": [0.4, 0.4, 0.01], "center": [0, 0, -0.013], "friction": 1.0}, "bodies": bodies,
        "dump_body": b - 1, "dump_ticks": ticks}
p = subprocess.run([oracles.rapier_binary()], input=json.dumps(spec), capture_output=True, text=True, check=True)
for line in p.stderr.splitlines():
    if not line.startswith("{"):
        continue
    d = json.loads(line)
    rows = [r for r in d["rows"] if r["other"] == a - 1]
    print("tick", d["tick"], "rows", len(rows))
    for r in rows:
        print("  ", {k: (round(v, 6) if isinstance(v, float) else ([round(x, 6) for x in v] if isinstance(v, list) else v)) for k, v in r.items()})
