"""ONE-TIME converter: SO-101 MJCF -> versioned legophys robot file. Dev tool; imports mujoco.

    python rust/legophys/robot/convert_mjcf.py SOURCE.xml OUT.json [--assets DIR] [--keep-free-bodies]

The robot file holds everything the native engine needs to build the arm without MuJoCo:
  mjcf_source   normalized MJCF text parsed natively by arm::Arm::load (kinematic tree, joint axes/limits,
                link frames, per-link inertials, jaw pads, sts3215 servo kp/kv/forcerange/armature/frictionloss)
  description   World.from_compiled payload (base pose, initial q, link collision geoms incl. convex mesh
                vertices, compiled welded link inertials, allowed self-contact pairs, fixed geoms, dt)
  sites/cameras frames on arm links (link index = arm_fk/arm_poses order)
  joints/actuators  limits and servo parameters (informational; the engine reads mjcf_source)
  fk_reference  MuJoCo link poses at the initial q (load-time self check)
plus provenance (source sha256, mesh sha256s, mujoco version, converter sha256).
Runtime loader: legophys.robot_file.load(path) (no MuJoCo).
"""
import argparse, hashlib, json, xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from legophys import mjcf_scene

SCHEMA = "legophys-robot-v1"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def strip_free_bodies(xml_text):
    root = ET.fromstring(xml_text)
    wb = root.find("worldbody")
    for c in list(wb):
        if c.tag == "body" and (c.find("freejoint") is not None or c.find("joint[@type='free']") is not None):
            wb.remove(c)
    return ET.tostring(root, encoding="unicode")


def convert(src: Path, out: Path, assets: Path | None = None, keep_free: bool = False):
    raw = src.read_bytes()
    text = raw.decode() if keep_free else strip_free_bodies(raw.decode())
    tmp = src.parent / (src.stem + ".robotfile-tmp.xml") if keep_free else out.with_suffix(".source.xml")
    tmp.write_text(text)
    try:
        source, description, model, data, names, radii = mjcf_scene.compile_scene(tmp, assets)
    finally:
        tmp.unlink()
    arm_bodies = [int(b) for b in model.jnt_bodyid[:6]]

    def link_of(body):
        while body not in arm_bodies and body != 0:
            body = int(model.body_parentid[body])
        return arm_bodies.index(body) if body in arm_bodies else None

    def frame_on_link(body, xpos, xmat):
        link = link_of(body)
        ref_p, ref_r = (np.zeros(3), np.eye(3)) if link is None else (
            data.xpos[arm_bodies[link]], data.xmat[arm_bodies[link]].reshape(3, 3))
        q = np.empty(4)
        mj.mju_mat2Quat(q, (ref_r.T @ xmat.reshape(3, 3)).ravel())
        return {"link": link, "xyz_m": (ref_r.T @ (xpos - ref_p)).tolist(), "wxyz": q.tolist(),
                "mjcf_body": model.body(body).name}
    sites = {model.site(i).name: frame_on_link(int(model.site_bodyid[i]), data.site_xpos[i], data.site_xmat[i])
             for i in range(model.nsite) if model.site(i).name}
    cameras = {model.camera(i).name: frame_on_link(int(model.cam_bodyid[i]), data.cam_xpos[i], data.cam_xmat[i])
               for i in range(model.ncam) if model.camera(i).name}
    root = ET.fromstring(text)
    meshdir = Path(assets) if assets else (src.parent / root.find("compiler").get("meshdir", "."))
    used = sorted({m.get("file") for m in root.iter("mesh") if m.get("file")})
    doc = {
        "schema": SCHEMA,
        "robot": "so101",
        "provenance": {
            "source_mjcf_path": str(src), "source_mjcf_sha256": sha(raw), "free_bodies_stripped": not keep_free,
            "mesh_assets_sha256": {f: sha((meshdir / f).read_bytes()) for f in used},
            "mujoco_version": mj.__version__,
            "converter_sha256": sha(Path(__file__).read_bytes()),
            "mjcf_scene_sha256": sha(Path(mjcf_scene.__file__).read_bytes()),
        },
        "mjcf_source": source,
        "description": description,
        "joints": [{"name": model.joint(i).name, "range": model.jnt_range[i].tolist()} for i in range(6)],
        "actuators": [{"name": model.actuator(i).name, "kp": float(model.actuator_gainprm[i, 0]),
                       "kv": float(-model.actuator_biasprm[i, 2]), "forcerange": model.actuator_forcerange[i].tolist()}
                      for i in range(model.nu)],
        "links": [model.body(b).name for b in arm_bodies],
        "sites": sites,
        "cameras": cameras,
        "fk_reference": {"q": data.qpos[:6].tolist(),
                         "link_xyz_m": [data.xpos[b].tolist() for b in arm_bodies],
                         "link_wxyz": [data.xquat[b].tolist() for b in arm_bodies]},
    }
    blob = json.dumps(doc, indent=1, allow_nan=False, sort_keys=True).encode()
    out.write_bytes(blob)
    out.with_name(out.name + ".sha256").write_text(f"{sha(blob)}  {out.name}\n")
    return sha(blob)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--assets", type=Path)
    ap.add_argument("--keep-free-bodies", action="store_true")
    a = ap.parse_args()
    print(convert(a.source, a.out, a.assets, a.keep_free_bodies))
