"""CPU independent80-digit local-operand geometry falsifier on original13 states.

No foreign FK operands, native restore/step, old projection helper, render,
teacher eligibility, tolerance adoption or historical label/hash edits.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import platform
import sys
import warnings

import mujoco as mj
import numpy as np

from so101.camera_geometry_audit import GeometryAudit, Pose

CANDIDATE_SHA = "f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18"
LOCAL_FIELDS = ("qpos0", "body_parentid", "body_pos", "body_quat", "body_jntadr", "body_jntnum",
                "jnt_type", "jnt_qposadr", "jnt_pos", "jnt_axis", "geom_bodyid", "geom_pos", "geom_quat",
                "geom_type", "geom_size", "geom_group", "geom_dataid", "mesh_vertadr", "mesh_vertnum", "mesh_vert",
                "cam_bodyid", "cam_pos", "cam_quat", "cam_mode", "cam_fovy")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def audit(root):
    pins = []
    def local(value):
        text = str(value)
        assert text.count("/lego-robot-data/") == 1
        result = (root / text.split("/lego-robot-data/", 1)[1]).resolve()
        assert result.is_relative_to(root.resolve())
        return result
    def pin(path, expected=None):
        actual = digest(path)
        if expected is not None:
            assert actual == expected, str(path)
        pins.append(dict(path=str(path), sha256=actual))
        return Path(path)
    candidate_path = pin(root / "outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/revision-002/candidate.json", CANDIDATE_SHA)
    candidate = json.loads(candidate_path.read_text())
    xml = pin(local(candidate["source_scene"]["xml_path"]), candidate["source_scene"]["xml_sha256"])
    assets = {}
    for item in candidate["assets"]:
        path = pin(local(item["path"]), item["sha256"])
        assert path.name not in assets
        assets[path.name] = path.read_bytes()
    episode = json.loads(pin(local(candidate["source_episode"]["path"]), candidate["source_episode"]["sha256"]).read_text())
    mapping = episode["mapping"]
    tape_info = candidate["original_source_graph"][candidate["source_segment"]]["files"]["full-actual-frames.jsonl"]
    tape = pin(xml.parent / Path(tape_info["path"]).name, tape_info["sha256"])
    wanted = {label["source_state_sha256"]: label["ordinal"] for label in candidate["labels"]}
    assert len(wanted) == 13
    states = {}
    with tape.open() as stream:
        for row_index, line in enumerate(stream):
            record = json.loads(line)
            for side in ("pre", "post"):
                state = record[side]
                key = hashlib.sha256(canonical(state).encode()).hexdigest()
                if key in wanted and wanted[key] not in states:
                    states[wanted[key]] = dict(source_row=row_index, source_side=side, source_state_sha256=key, state=state)
    assert set(states) == set(range(13))
    # Original XML and pinned VFS. Local model input identity is shared with the
    # compiler; the reference never calls MuJoCo FK or reads its derived arrays.
    model = mj.MjModel.from_xml_string(xml.read_text(), assets=assets)
    local_identity = {name: dict(shape=list(getattr(model, name).shape), dtype=str(getattr(model, name).dtype),
                                 sha256=hashlib.sha256(getattr(model, name).tobytes()).hexdigest()) for name in LOCAL_FIELDS}
    reference = GeometryAudit(80)
    target = model.body(mapping["body_names"][0]).id
    target_vertices = {}
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != target:
            continue
        if model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
            target_vertices[geom] = [tuple(reference.mp.mpf(float(model.geom_size[geom, i])) * signs[i] for i in range(3))
                                     for signs in itertools.product((-1, 1), repeat=3)]
        elif model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[geom])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            target_vertices[geom] = [reference.numbers(v) for v in model.mesh_vert[start:start+count]]
        else:
            raise ValueError(f"Unsupported target geometry{geom}")
    assert len(target_vertices) == 61, "Full original61-cell target population required"
    camera_id = model.camera("wrist_cam").id
    rows, observed_warnings = [], []
    for ordinal in range(13):
        source = states[ordinal]
        state = source["state"]
        data = mj.MjData(model)
        data.qpos[:6] = state["joint_positions_rad"]
        for name, address, pose in zip(mapping["body_names"], mapping["qpos_offsets"], state["body_poses_xyz_wxyz"], strict=True):
            body = model.body(name).id
            assert int(model.jnt_qposadr[int(model.body_jntadr[body])]) == address
            data.qpos[address:address+7] = pose
        assigned = data.qpos.copy()
        independent = reference.forward(model, assigned)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mj.mj_fwdPosition(model, data)  # Comparison only, never a reference operand.
        for warning in caught:
            item = dict(ordinal=ordinal, category=warning.category.__name__, message=str(warning.message),
                        filename=warning.filename, lineno=warning.lineno)
            observed_warnings.append(item)
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
        assert data.qpos.tobytes() == assigned.tobytes()
        row = dict(ordinal=ordinal, source_row=source["source_row"], source_side=source["source_side"],
                   source_state_sha256=source["source_state_sha256"], qpos_sha256=hashlib.sha256(assigned.tobytes()).hexdigest(),
                   actual_camera_sha256=hashlib.sha256(data.cam_xpos.tobytes()+data.cam_xmat.tobytes()).hexdigest(), populations={})
        for key, positions, matrices in (("bodies", data.xpos, data.xmat), ("geoms", data.geom_xpos, data.geom_xmat),
                                          ("cameras", data.cam_xpos, data.cam_xmat)):
            metrics = []
            for index, (pose, position, matrix) in enumerate(zip(independent[key], positions, matrices, strict=True)):
                delta = tuple(a-b for a, b in zip(pose.position, reference.numbers(position)))
                metric = dict(index=index, translation_error_m=float(reference.norm(delta)),
                              **reference.matrix_metrics(pose, matrix.reshape(3, 3)))
                if key == "bodies":
                    metric["quaternion_rotation_error_rad"] = float(reference.relative_angle(pose, data.xquat[index]))
                metrics.append(metric)
            row["populations"][key] = metrics
        cam = independent["cameras"][camera_id]
        actual_cam_pos = reference.numbers(data.cam_xpos[camera_id])
        actual_cam_mat = [reference.numbers(v) for v in data.cam_xmat[camera_id].reshape(3, 3)]
        focal = reference.mp.mpf(240) / (2 * reference.mp.tan(reference.mp.mpf(float(model.cam_fovy[camera_id])) * reference.mp.pi / 360))
        world_errors, pixel_errors, depth_errors = [], [], []
        for geom, vertices in target_vertices.items():
            actual_pos = reference.numbers(data.geom_xpos[geom])
            actual_matrix = [reference.numbers(v) for v in data.geom_xmat[geom].reshape(3, 3)]
            for vertex in vertices:
                expected_world = reference.point(independent["geoms"][geom], vertex)
                actual_world = tuple(actual_pos[i] + sum(actual_matrix[i][j]*vertex[j] for j in range(3)) for i in range(3))
                world_errors.append(float(reference.norm(tuple(a-b for a, b in zip(expected_world, actual_world)))))
                expected = reference.project(cam, expected_world, fovy_deg=model.cam_fovy[camera_id])
                difference = tuple(a-b for a, b in zip(actual_world, actual_cam_pos))
                xyz = tuple(sum(difference[j]*actual_cam_mat[j][i] for j in range(3)) for i in range(3))
                depth = -xyz[2]
                assert depth > 0
                uv = (160 + focal*xyz[0]/depth, 120 - focal*xyz[1]/depth)
                pixel_errors.append(float(max(abs(expected[i]-uv[i]) for i in range(2))))
                depth_errors.append(float(abs(expected[2]-depth)))
        row["target_geometry_vertices"] = dict(geoms=len(target_vertices), vertices=len(world_errors),
                                         world_max_error_m=max(world_errors), uv_max_error_px=max(pixel_errors),
                                         depth_max_error_m=max(depth_errors))
        rows.append(row)
    maxima = {key: max(metric[key] for row in rows for population in row["populations"].values() for metric in population)
              for key in ("translation_error_m", "rotation_angle_rad", "rotation_entry_max_abs", "orthogonality_max_abs")}
    return dict(status="CPU independent local-operand characterization completed", digits=80, states=rows, maxima=maxima,
                target_vertex_max_uv_error_px=max(row["target_geometry_vertices"]["uv_max_error_px"] for row in rows),
                local_model_inputs=local_identity, pins=pins, warnings=observed_warnings,
                runtime=dict(executable=sys.executable, platform=platform.platform(), numpy=np.__version__, mujoco=mj.__version__,
                             mpmath=importlib.metadata.version("mpmath")),
                source_sha256={str(Path(__file__)): digest(__file__),
                               "src/so101/camera_geometry_audit.py": digest(Path(__file__).resolve().parents[1]/"src/so101/camera_geometry_audit.py")},
                explicit_calls=dict(independent_local_fk=13, mujoco_fwdPosition_comparison=13, native_step=0, renders=0, label_helpers=0),
                historical_gate_changed=False, production_tolerance_adopted=False,
                limits=["Compiled local model identity shared; not an independent XML compiler.",
                        "Reference normalizes quaternion/axis inputs and composes ideal rigid transforms at80digits; not a replay of floating MuJoCo operations.",
                        "One original13-state hold population; no universal cross-host/corpus bound.",
                        "No old NumPy projection helper called; no safety conclusion about its unclassified warnings."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("states", "pins", "local_model_inputs")}, indent=2))
