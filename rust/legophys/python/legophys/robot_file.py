"""Load a legophys robot file (written once by rust/legophys/robot/convert_mjcf.py). No MuJoCo.

    world, robot = legophys.robot_file.load(path)
    q, err_m, err_rad, ok = robot.ik(world, "grasp", xyz_m, yaw)
    pose = robot.site_pose(world, "grasp", q)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ._native import World

SCHEMA = "legophys-robot-v1"


class Robot:
    def __init__(self, doc: dict, sha256: str):
        self.doc, self.sha256 = doc, sha256
        self.sites = doc["sites"]
        self.cameras = doc["cameras"]
        self.joints = doc["joints"]
        self.links = doc["links"]

    def site(self, name):
        s = self.sites.get(name) or self.cameras.get(name)
        if s is None or s["link"] is None:
            raise KeyError(f"{name}: no site/camera on an arm link")
        return s

    def site_pose(self, world: World, name: str, q):
        s = self.site(name)
        return world.arm_fk(list(map(float, q)), s["link"], s["xyz_m"], s["wxyz"])[0]

    def ik(self, world: World, name: str, position_m, yaw: float = 0., seed=None, **kw):
        s = self.site(name)
        return world.arm_ik(list(map(float, position_m)), float(yaw), None if seed is None else list(map(float, seed)),
                            s["link"], s["xyz_m"], s["wxyz"], **kw)


def load(path, check_fk: bool = True):
    blob = Path(path).read_bytes()
    doc = json.loads(blob)
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"unsupported robot file schema {doc.get('schema')!r}")
    world = World.from_compiled(doc["mjcf_source"], json.dumps(doc["description"], allow_nan=False))
    robot = Robot(doc, hashlib.sha256(blob).hexdigest())
    if check_fk:
        ref = doc["fk_reference"]
        for frame, xyz, wxyz in zip(world.arm_fk(ref["q"]), ref["link_xyz_m"], ref["link_wxyz"], strict=True):
            if max(abs(a - b) for a, b in zip(frame[:3], xyz)) > 1e-7 or abs(sum(a * b for a, b in zip(frame[3:], wxyz))) < 1 - 1e-8:
                raise ValueError("robot file FK self-check failed: native FK != recorded reference")
    return world, robot
