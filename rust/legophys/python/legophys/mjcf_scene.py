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


def welded_inertia(model, data, body):
    """Aggregate compiled welded mass properties in the moving link frame (SI).

    This is admission evidence only: Rust retains its established inertials.
    Include visual/noncontact bodies too, since they can carry real mass.
    """
    members = np.flatnonzero(model.body_weldid == body)
    mass = model.body_mass[members]
    relative = data.xmat[body].reshape(3, 3).T
    centers = (data.xipos[members] - data.xpos[body]) @ relative.T
    total = mass.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('compiled arm inertia mismatch: invalid total mass')
    center = (mass[:, None] * centers).sum(axis=0) / total
    tensor = np.zeros((3, 3))
    for child, weight, position in zip(members, mass, centers, strict=True):
        rotation = relative @ data.ximat[child].reshape(3, 3)
        offset = position - center
        tensor += (rotation @ np.diag(model.body_inertia[child]) @ rotation.T
                   + weight * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)))
    return dict(mass=float(total), center=center.tolist(), tensor=tensor.tolist())


def load(path: Path, assets: Path | None = None, qpos=None):
    """Compile a canonical scene; return (World, body names, radii_m, dt_s).

    If assets is omitted, meshdir resolves relative to the XML (as MJCF does).
    qpos defaults to model.qpos0; initial velocities are zero. No mj_step call.
    Zero free bodies is valid: native catalog parts may be appended afterwards.
    """
    source, description, model, data, names, radii = compile_scene(path, assets, qpos)
    world = World.from_compiled(source, json.dumps(description, allow_nan=False))
    for frame, body in zip(world.arm_poses(), model.jnt_bodyid[:6], strict=True):
        np.testing.assert_allclose(frame[:3], data.xpos[body], atol=1e-7)
        assert abs(np.dot(frame[3:], data.xquat[body])) > 1 - 1e-8
    return world, names, np.asarray(radii), model.opt.timestep


def compile_scene(path: Path, assets: Path | None = None, qpos=None):
    """MuJoCo compile step of `load`: (normalized MJCF source, from_compiled description, model, data,
    body names, radii). Used by `load` and by the one-time robot-file converter."""
    path = Path(path).resolve()
    xml = ET.parse(path)
    compiler = xml.find("compiler")
    if compiler is None:
        raise ValueError("canonical scene requires an explicit compiler")
    assets = Path(assets).resolve() if assets is not None else (path.parent / compiler.get("meshdir", ".")).resolve()
    if compiler.get("angle") != "radian":
        raise ValueError("canonical arm decoder requires compiler angle=radian")
    compiler.set("meshdir", str(assets))
    source = ET.tostring(xml.getroot(), encoding="unicode")
    model = mj.MjModel.from_xml_string(source)
    # Native gravity/bias has no per-body compensation term. Reject the
    # compiled request rather than silently importing uncompensated dynamics.
    unsupported_gravcomp = np.flatnonzero(
        ~np.isfinite(model.body_gravcomp) | (model.body_gravcomp != 0)
    )
    if unsupported_gravcomp.size:
        body = int(unsupported_gravcomp[0])
        value = float(model.body_gravcomp[body])
        raise ValueError(
            f"unsupported compiled body gravity compensation: body_id={body} "
            f"name={model.body(body).name!r} gravcomp={value!r}; only finite zero is supported"
        )
    # Parent filtering is decoded into explicit allowed self-contact pairs.
    # Every other nondefault flag requests semantics this engine does not
    # implement; checking the gravity vector alone misses disabled gravity.
    unsupported_disable = int(model.opt.disableflags) & ~int(mj.mjtDisableBit.mjDSBL_FILTERPARENT)
    if unsupported_disable or model.opt.enableflags:
        raise ValueError(
            f"unsupported compiled option flags: disable=0x{unsupported_disable:x}, "
            f"enable=0x{int(model.opt.enableflags):x}; only filterparent=disable is supported"
        )
    data = mj.MjData(model)
    qpos = model.qpos0.copy() if qpos is None else np.asarray(qpos, dtype=float)
    if qpos.shape != (model.nq,) or not np.isfinite(qpos).all():
        raise ValueError("qpos must contain exactly model.nq finite values")
    data.qpos[:] = qpos
    mj.mj_kinematics(model, data)
    mj.mj_fwdPosition(model, data)
    if model.nu != 6 or list(model.actuator_trnid[:, 0]) != list(range(6)):
        raise ValueError("expected canonical six position actuators in joint order")
    if (model.njnt < 6 or np.any(model.jnt_type[:6] != mj.mjtJoint.mjJNT_HINGE)
            or list(model.jnt_qposadr[:6]) != list(range(6))
            or not np.allclose(model.jnt_axis[:6], [0, 0, 1], atol=0, rtol=0)):
        raise ValueError("expected six canonical z-axis hinges followed by free objects")
    if not np.array_equal(model.jnt_pos[:6], np.zeros((6, 3))):
        raise ValueError("offset hinge anchors are unsupported")
    motor = xml.find(".//default[@class='sts3215']/position")
    joint = xml.find(".//default[@class='sts3215']/joint")
    if motor is None or joint is None:
        raise ValueError("expected explicit sts3215 actuator and joint defaults")
    kp, kv = float(motor.get("kp")), float(motor.get("kv"))
    force = np.fromstring(motor.get("forcerange"), sep=" ")
    if (force.shape != (2,) or force[0] != -force[1]
            or not np.all(model.actuator_gainprm[:, 0] == kp)
            or not np.all(model.actuator_biasprm[:, :3] == [0, -kp, -kv])
            or not np.all(model.actuator_forcerange == force)
            or not np.all(model.actuator_gear[:, 0] == 1)
            or not np.all(model.actuator_dyntype == mj.mjtDyn.mjDYN_NONE)
            or not np.all(model.dof_damping[:6] == float(joint.get("damping")))
            or not np.all(model.dof_armature[:6] == float(joint.get("armature")))):
        raise ValueError("per-joint or noncanonical actuator dynamics are unsupported")
    if model.npair or model.neq or model.ntendon:
        raise ValueError("explicit contact pairs, equality constraints and tendons are unsupported")
    if not np.array_equal(model.opt.gravity, [0, 0, -9.81]):
        raise ValueError("only world gravity [0, 0, -9.81] is supported")
    if not np.isfinite(model.opt.timestep) or model.opt.timestep <= 0:
        raise ValueError("invalid timestep")
    active = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    weld = model.body_weldid[model.geom_bodyid]

    def geoms(body):
        return active[weld[active] == body].tolist()

    def geometry(g, body):
        if model.nuser_geom and np.any(model.geom_user[g]):
            raise ValueError("custom geom user data (including hollow tubes) is unsupported")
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

    # All cross-compound contacts are currently unconditional. Refuse masks
    # or excludes we cannot reproduce rather than silently adding collisions.
    arm_welds = set(map(int, model.jnt_bodyid[:6]))
    groups = {int(w): active[weld[active] == w] for w in set(weld[active])}
    for wa, ga in groups.items():
        for wb, gb in groups.items():
            if wa >= wb or (wa in arm_welds and wb in arm_welds):
                continue
            for a in ga:
                enabled = ((model.geom_contype[a] & model.geom_conaffinity[gb]) |
                           (model.geom_contype[gb] & model.geom_conaffinity[a]))
                if not enabled.all():
                    raise ValueError("unsupported collision mask outside arm self-contact")
    for signature in model.exclude_signature:
        a, b = int(signature) >> 16, int(signature) & 65535
        if int(model.body_weldid[a]) not in arm_welds or int(model.body_weldid[b]) not in arm_welds:
            raise ValueError("unsupported body exclude outside arm self-contact")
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
        if any(model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE for g in parts):
            raise ValueError("dynamic planes are unsupported")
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
        body_names=names,
        joint_names=[model.joint(i).name for i in range(6)],
        link_names=[model.body(i).name for i in model.jnt_bodyid[:6]],
        qpos_offsets=model.jnt_qposadr[6:].tolist(),
        base=pose(data.xpos[base], data.xquat[base]),
        fixed=[geometry(g, 0) for g in geoms(0)],
        links=[[geometry(g, body) for g in group]
               for group, body in zip(links, model.jnt_bodyid[:6], strict=True)],
        link_inertials=[welded_inertia(model, data, body) for body in model.jnt_bodyid[:6]],
        allowed=list(self_pairs(model, links)))
    return source, description, model, data, names, radii
