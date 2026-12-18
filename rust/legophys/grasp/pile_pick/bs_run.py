"""Run one pick with a base_search result: bs_run.py BS.json OUT.npz [KEY=VAL ...] (env as dense_run otherwise)."""
import json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
bs = json.loads(open(sys.argv[1]).read())
assert bs["status"] == "ok", bs
env = dict(os.environ, TARGET=str(bs["target"]))
for k in ("TILT_JSON", "HEADING_IDX", "GOAL", "START_POSES"):
    env.pop(k, None)
env.update({k: bs[k] for k in ("PILE_YAW_DEG", "OFFX", "OFFY", "TILT_JSON", "HEADING_IDX") if k in bs})
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    env[k] = v
sys.exit(subprocess.run([sys.executable, "-u", str(HERE / "dense_run.py"), sys.argv[2]], env=env).returncode)
