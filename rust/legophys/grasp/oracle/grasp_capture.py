"""Capture the perf helper's grasp harness (helper/physics-stress-perf/grasp grasp_stress.py) as a mujoco-free
fixture: from_compiled (xml, description), the brick (manifest text, pose) and the control() goal schedule as
(goal, ticks). Run in a venv with mujoco, from the grasp worktree root:
    PYTHONPATH=src python <fasttests>/grasp_capture.py OUT.json -- <grasp_stress args>
"""
import json, sys, runpy

out, args = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
import legophys
try:
    import legophys.mjcf_scene as ms
except ImportError:  # robot-file wheels have no mjcf_scene; robot_file.World is patched below
    ms = type("ms", (), {})()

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

    def add_catalog_part(self, text, xyz, wxyz):
        cap["parts"].append({"manifest": json.loads(text), "xyz": list(map(float, xyz)), "wxyz": list(map(float, wxyz)),
                             "at_tick": int(self._w.tick)})
        return self._w.add_catalog_part(text, xyz, wxyz)

    def add_static_box(self, center, half, wxyz, mat=None):
        cap.setdefault("static_boxes", []).append({"center": list(map(float, center)), "half": list(map(float, half)),
                                                   "wxyz": list(map(float, wxyz))})
        return self._w.add_static_box(center, half, wxyz, mat)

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
import legophys.robot_file as rf  # robot-file harness (servo branch) builds via robot_file.World
rf.World = W
sys.argv = ["grasp_stress.py"] + args
try:
    runpy.run_path(__import__("os").environ.get("GRASP_HARNESS", "rust/legophys/grasp/grasp_stress.py"), run_name="__main__")
finally:
    pass
cap["source"] = {"harness": "helper/physics-stress-perf/grasp grasp_stress.py @d5b54ec", "args": args}
json.dump(cap, open(out, "w"))
print("captured", len(cap["schedule"]), "segments", sum(t for _, t in cap["schedule"]), "ticks", len(cap["parts"]), "parts")
