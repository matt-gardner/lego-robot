"""Run pp_record (via dense_run) for an ok dense_scan record: sets PILE, TARGET, PILE_YAW_DEG, OFFX/OFFY, TILT_JSON
(tilted plans) or HEADING_IDX (vertical plans), then execs dense_run.py.
usage: dense_go.py SCAN.jsonl TARGET OUT.npz"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
scan, T, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
for l in open(scan):
    r = json.loads(l)
    if r["audit"]["i"] == T and r["ok"]:
        break
else:
    sys.exit(f"no ok record for target {T} in {scan}")
p = [x for x in r["placements"] if x["ok"]][0]; c = p["cand"]
env = dict(os.environ, PILE=r["pile"], TARGET=str(T), PILE_YAW_DEG=repr(p["PILE_YAW_DEG"]), OFFX=repr(p["OFFX"]), OFFY=repr(p["OFFY"]))
if c.get("tilt_json"):
    env["TILT_JSON"] = c["tilt_json"]
else:
    env["HEADING_IDX"] = str(c["heading_idx"])
os.execve(sys.executable, [sys.executable, "-u", str(HERE / "dense_run.py"), out], env)
