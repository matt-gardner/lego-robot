"""Compile canonical MJCF for legophys; MuJoCo never advances the simulation."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from legophys import World


def pose(xyz, quat):
    return {"xyz": xyz.tolist(), "quat": quat.tolist()}


def self_pairs(model, links):
    """Resolve MJCF body and geom filters before grouping welded links."""
    excluded = set(model.exclude_signature.tolist())
    parents = not model.opt.disableflags & mj.mjtDisableBit.mjDSBL_FILTERPARENT
    for i, first in enumerate(links):
        for j, second in enumerate(links[:i]):
            for u, a in enumerate(first):
                for v, b in enumerate(second):
                    x, y = sorted((int(model.geom_bodyid[a]), int(model.geom_bodyid[b])))
                    if (x << 16) + y in excluded:
                        continue
                    r, s = model.body_weldid[[x, y]]
                    if r == s or (parents and r and s and
                                  r == model.body_weldid[model.body_parentid[s]]):
                        continue
                    if (model.geom_contype[a] & model.geom_conaffinity[b] or
                            model.geom_contype[b] & model.geom_conaffinity[a]):
                        yield i, j, u, v


def load(path: Path, assets: Path, qpos):
    xml = ET.parse(path)
    xml.find("compiler").set("meshdir", str(assets.resolve()))
    source = ET.tostring(xml.getroot(), encoding="unicode")
    model = mj.MjModel.from_xml_string(source)
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_kinematics(model, data)
    mj.mj_fwdPosition(model, data)
    if model.nu != 6 or list(model.actuator_trnid[:, 0]) != list(range(6)):
        raise ValueError("expected canonical six position actuators in joint order")
    active = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    weld = model.body_weldid[model.geom_bodyid]

    def geoms(body):
        return active[weld[active] == body].tolist()

    def geometry(g, body):
        kind = mj.mjtGeom(model.geom_type[g]).name.removeprefix("mjGEOM_").lower()
        relative = data.xmat[body].reshape(3, 3).T
        orientation = relative @ data.geom_xmat[g].reshape(3, 3)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, orientation.ravel())
        vertices = []
        if kind == "mesh":
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].tolist()
        return dict(kind=kind, size=model.geom_size[g].tolist(), vertices=vertices,
                    pose=pose(relative @ (data.geom_xpos[g] - data.xpos[body]), quat))

    base = model.body("base").id
    links = [geoms(body) for body in model.jnt_bodyid[:6]]
    objects, names, radii = [], [], []
    for j in range(6, model.njnt):
        if model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("expected free joint for each pile object")
        body = model.jnt_bodyid[j]
        candidates = geoms(body)
        solids = [g for g in candidates if "__solid_" in model.geom(g).name]
        parts = solids or candidates
        if not parts:
            raise ValueError(f"no collision geometry on {model.body(body).name}")
        objects.append(dict(
            pose=pose(data.xpos[body], data.xquat[body]),
            inertial=pose(model.body_ipos[body], model.body_iquat[body]),
            mass=float(model.body_mass[body]), diagonal=model.body_inertia[body].tolist(),
            friction=float(model.geom_friction[parts, 0].max()),
            geoms=[geometry(g, body) for g in parts]))
        names.append(model.body(body).name)
        ids = np.flatnonzero(model.geom_bodyid == body)
        radii.append(float(np.max(np.linalg.norm(data.geom_xpos[ids] - data.xipos[body],
                                                axis=1) + model.geom_rbound[ids])))
    description = dict(
        dt=model.opt.timestep, q=data.qpos[:6].tolist(), objects=objects,
        base=pose(data.xpos[base], data.xquat[base]),
        fixed=[geometry(g, 0) for g in geoms(0)],
        links=[[geometry(g, body) for g in group]
               for group, body in zip(links, model.jnt_bodyid[:6], strict=True)],
        allowed=list(self_pairs(model, links)))
    world = World.from_compiled(source, json.dumps(description, allow_nan=False))
    for frame, body in zip(world.arm_poses(), model.jnt_bodyid[:6], strict=True):
        np.testing.assert_allclose(frame[:3], data.xpos[body], atol=1e-7)
        assert abs(np.dot(frame[3:], data.xquat[body])) > 1 - 1e-8
    return world, names, np.asarray(radii), model.opt.timestep
