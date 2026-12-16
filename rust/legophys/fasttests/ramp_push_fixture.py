"""Derive push_pile_v4_0001_20mm_s_ramp.json from the step-goal capture (run from fasttests dir).

The original capture (grasp_capture.py around push_pile.py) holds one control() goal per 5 mm IK waypoint for
500 ticks, so the servo jumped each waypoint at ~0.3 m/s and then stopped. push_pile.py now ramps the goal
linearly from the previous waypoint to the next one over the segment's 500 ticks (one control() per tick).
This keeps every captured value (parts, settle, waypoint goals, segment lengths) bit-identical and only adds
the timing descriptor the scene replays:
  ramp = {"from_segment": 3, "ticks": 500}: for segment i >= from_segment, tick k = 1..ticks of the segment
  commands goal[i-1] + (goal[i] - goal[i-1]) * k / ticks; any remaining ticks of the segment hold goal[i].
Segments 0-2 (settle, above start, first waypoint) are unchanged step goals, as in push_pile.py.
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "fixtures", "push_pile_v4_0001_20mm_s.json")
dst = os.path.join(HERE, "fixtures", "push_pile_v4_0001_20mm_s_ramp.json")
fx = json.load(open(src))
s = fx["schedule"]
FROM, TICKS = 3, 500
assert [n for _, n in s[:3]] == [2000, 3000, 2000], [n for _, n in s[:3]]
assert all(n == TICKS for _, n in s[FROM:-1]) and s[-1][1] >= TICKS, "sweep segments must be 500 ticks"
fx["ramp"] = {"from_segment": FROM, "ticks": TICKS,
              "note": "goals ramp linearly between consecutive waypoints (push_pile.py per-tick interpolation)"}
fx["source"] = dict(fx["source"], derived_from="push_pile_v4_0001_20mm_s.json", derivation="ramp_push_fixture.py")
with open(dst, "w") as f:
    json.dump(fx, f)
print("wrote", dst, len(s), "segments")
