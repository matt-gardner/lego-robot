"""gen30 driver (bench.py's gen30 without stderr capture). usage: gen30_run.py REPO"""
import sys, os
REPO = sys.argv[1]
sys.path[:0] = [os.path.join(REPO, "rust", "legophys", "fasttests"), os.path.join(REPO, "scripts")]
import numpy as np
import build_large_catalog_piles as g
from pathlib import Path
_, _, parts, _, _ = g.load_list(Path("/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v22.json"), (), None, True)
r = g.build_pile(np.random.default_rng(11), parts, 30, 6, 2.0, 0.04)
print("passed", r["passed"], "ticks", r["ticks"])
