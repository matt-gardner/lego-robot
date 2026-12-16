"""rest88 driver (bench.py's rest88 without capture): s203 tick-14000 pile cold, 50 + 300 ticks. usage (fasttests dir): rest88_run.py"""
import json, sys
sys.path.insert(0, ".")
from frozen import load_state
from lp_scene import Scene
st = load_state("states/s203_tick14000.json")
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
w.step(350)
