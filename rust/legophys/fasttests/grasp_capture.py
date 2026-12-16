"""Capture the perf helper's grasp harness (helper/physics-stress-perf/grasp grasp_stress.py) as a mujoco-free
fixture: from_compiled (xml, description), the brick (manifest text, pose) and the control() goal schedule as
(goal, ticks). Run in a venv with mujoco, from the grasp worktree root:
    PYTHONPATH=src python <fasttests>/grasp_capture.py OUT.json -- <grasp_stress args>
"""
import json, os, sys, runpy

out, args = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
import legophys
try:
    import legophys.mjcf_scene as ms
except ImportError:
    import types
    ms = types.SimpleNamespace()

Real = legophys.World
cap = {"compiled": None, "parts": [], "schedule": []}


class Proxy:
    def __init__(self, w):
        object.__setattr__(self, "_w", w)
        object.__setattr__(self, "_goal", None)
        object.__setattr__(self, "_ticks", 0)

    def _flush(self):
        pass

    def control(self, goal):
        cap["schedule"].append([[float(x) for x in goal], 0])
        return self._w.control(goal)

    def step(self, n=1):
        if cap["schedule"]:
            cap["schedule"][-1][1] += n
        else:
            cap.setdefault("pre_ticks", 0)
            cap["pre_ticks"] += n
        return self._w.step(n)

    def arm_ik(self, *args, **kw):
        r = self._w.arm_ik(*args, **kw)
        cap.setdefault("ik_calls", []).append({"segment": len(cap["schedule"]), "args": [list(a) if isinstance(a, (list, tuple)) else a for a in args],
                                               "kw": kw, "q": list(r[0])})
        return r

    def add_catalog_part(self, text, xyz, wxyz):
        cap["parts"].append({"manifest": json.loads(text), "xyz": list(map(float, xyz)), "wxyz": list(map(float, wxyz)),
                             "at_tick": int(self._w.tick)})
        return self._w.add_catalog_part(text, xyz, wxyz)

    def __getattr__(self, k):
        return getattr(self._w, k)


class W:
    @staticmethod
    def from_compiled(xml, desc):
        cap["compiled"] = {"xml": xml, "description": desc}
        return Proxy(Real.from_compiled(xml, desc))

    def __getattr__(self, k):
        return getattr(Real, k)


W.from_catalog_part = staticmethod(Real.from_catalog_part)
ms.World = W
try:
    import legophys.robot_file as rf
    rf.World = W
except ImportError:
    pass
script = os.environ.get("CAPTURE_SCRIPT", "rust/legophys/grasp/grasp_stress.py")
sys.argv = [script] + args
try:
    runpy.run_path(script, run_name="__main__")
finally:
    pass
cap["source"] = {"harness": os.environ.get("CAPTURE_SCRIPT", "grasp_stress.py"), "args": args}
json.dump(cap, open(out, "w"))
print("captured", len(cap["schedule"]), "segments", sum(t for _, t in cap["schedule"]), "ticks", len(cap["parts"]), "parts")
