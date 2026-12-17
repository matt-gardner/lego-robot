"""Snapshot format pin: every world saves as format 8 (Pair.curved_warm); formats 6/7 are read-only
(curved_warm restored empty; see src/pile/python/snapshot_legacy.rs). A format-6 prefix on an arm world is rejected. Exact round trip: identical bytes on re-save and identical
poses after 50 further ticks.  usage: PYTHONPATH=<pkg> python check_snapshot_formats.py"""
import json, os, sys
import numpy as np
import legophys
from legophys import robot_file
HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT = os.path.join(HERE, "robot", "so101.legophys-robot.json")
MANIFESTS = "/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/manifests"
part = open(os.path.join(MANIFESTS, "3003.json")).read()


def roundtrip(w, label, prefix):
    w.step(20)
    s = w.save()
    assert s[:10] == prefix, (label, s[:10])
    r = type(w).restore(s)
    assert r.save() == s, f"{label}: re-save differs"
    assert r.static_boxes() == w.static_boxes(), f"{label}: statics differ"
    w.step(50); r.step(50)
    assert np.array_equal(np.array(w.poses()), np.array(r.poses())), f"{label}: poses diverge"
    print(f"PASS {label}: {len(s)} bytes, statics {len(w.static_boxes())}")
    return s


# arm + statics
w, robot = robot_file.load(ROBOT)
if part:
    w.add_catalog_part(part, [0.2, 0.05, 0.02], [1, 0, 0, 0])
w.add_static_box([0.25, 0.0, 0.0075], [0.0025, 0.05, 0.0075], [1, 0, 0, 0])
s7 = roundtrip(w, "arm+statics", b"LEGOPHYS\x00\x08")
try:
    type(w).restore(b"LEGOPHYS\x00\x06" + s7[10:])
    raise SystemExit("FAIL format-6 arm snapshot was accepted")
except ValueError as e:
    print("PASS format-6 + arm rejected:", str(e)[:80])
# arm-free + statics (catalog world)
src = part or json.dumps(json.load(open(os.path.join(HERE, "fasttests", "parts", os.listdir(os.path.join(HERE, "fasttests", "parts"))[0]))))
c = legophys.World.from_catalog_part(src, xyz=[0, 0, 0.02], wxyz=[1, 0, 0, 0])
c.add_static_box([0.05, 0.0, 0.0075], [0.0025, 0.05, 0.0075], [1, 0, 0, 0])
roundtrip(c, "arm-free+statics", b"LEGOPHYS\x00\x08")
# arm-free without statics: no trailer
c2 = legophys.World.from_catalog_part(src, xyz=[0, 0, 0.02], wxyz=[1, 0, 0, 0])
s6 = roundtrip(c2, "arm-free plain", b"LEGOPHYS\x00\x08")
assert b"LPSTATICS" not in s6
print("ALL PASS")
