"""NEW opt-in local-FK wrist sensor schema; no old labels/gates are rewritten.

The caller explicitly supplies the published owned R3 component. Actual local
MuJoCo FK supplies every dynamic operand; no foreign FK/camera capture, BLAS,
NumPy projection/norm, error-policy change or warning suppression is used.
Output is geometric sensor metadata, never visibility/grade/admission evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math

SCHEMA = "experimental-live-wrist-local-R3-v1"
WIDTH, HEIGHT = 320, 240


class SensorDomainError(ValueError):
    pass


@dataclass(frozen=True)
class BoundaryUncertainty:
    """Explicit EXPERIMENTAL annotation margins, NOT production tolerances.

    This class does not assert these are globally qualified error bounds. A
    crossing is reported unresolved, never rounded into a favorable decision.
    """
    depth_abs_m: float
    pixel_abs_px: float
    provenance: str

    def __post_init__(self):
        if (type(self.depth_abs_m) is not float or type(self.pixel_abs_px) is not float or
            not math.isfinite(self.depth_abs_m) or not math.isfinite(self.pixel_abs_px) or
            self.depth_abs_m < 0 or self.pixel_abs_px < 0 or not self.provenance):
            raise SensorDomainError("Explicit finite nonnegative uncertainty margins/provenance required")


def _hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def data_binding(data):
    return {name: _hash(getattr(data, name)) for name in ("qpos", "xpos", "xquat", "xipos", "cam_xpos", "cam_xmat", "geom_xpos", "geom_xmat")}


def apply_portable_state(model, data, state, mapping):
    """Complete named source state -> real local FK. Never steps dynamics."""
    import mujoco as mj
    if model.njnt < 6 or [model.joint(i).name for i in range(6)] != mapping["joint_names"]:
        raise SensorDomainError("Actual joint-name mapping mismatch")
    if len(state["joint_positions_rad"]) != 6:
        raise SensorDomainError("All six actual source joints required")
    if not len(mapping["body_names"]) == len(mapping["qpos_offsets"]) == len(state["body_poses_xyz_wxyz"]):
        raise SensorDomainError("Complete body population/mapping required")
    if len(set(mapping["body_names"])) != len(mapping["body_names"]):
        raise SensorDomainError("Unique source body names required")
    # Validate a complete staged assignment BEFORE mutating actual local data.
    qpos = model.qpos0.tolist()
    qpos[:6] = state["joint_positions_rad"]
    covered = set(range(6))
    for name, address, pose in zip(mapping["body_names"], mapping["qpos_offsets"], state["body_poses_xyz_wxyz"], strict=True):
        body = model.body(name).id
        joint = int(model.body_jntadr[body])
        if (type(address) is not int or address < 6 or address+7 > model.nq or joint < 0 or
            model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE or model.jnt_qposadr[joint] != address or len(pose) != 7 or
            covered.intersection(range(address, address+7))):
            raise SensorDomainError("Actual free-body/qpos mapping mismatch")
        qpos[address:address+7] = pose
        covered.update(range(address, address+7))
    if covered != set(range(model.nq)):
        raise SensorDomainError("Complete assigned qpos required; no implicit missing bodies")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in qpos):
        raise SensorDomainError("Finite literal numeric source qpos required")
    data.qpos[:] = qpos
    assigned = data.qpos.tobytes()
    # Explicit public position/FK-only pipeline. No velocity, actuation,
    # acceleration, constraint solve or dynamics step is requested here.
    mj.mj_kinematics(model, data)
    mj.mj_fwdPosition(model, data)
    if data.qpos.tobytes() != assigned:
        raise SensorDomainError("Local FK changed assigned qpos")
    return data_binding(data)


class LiveWristSensor:
    @classmethod
    def from_owned_helper(cls, model, target_body_name, *, helper, build_receipt, uncertainty):
        """Preferred explicit producer entry point: validate actual ABI/source pins."""
        from so101.deterministic_r3 import load_r3_component
        return cls(model, target_body_name, load_r3_component(helper, build_receipt), uncertainty)

    def capture_portable_state(self, data, state, mapping, *, frame_identity):
        """Own the local state->FK->sensor chain; leave same data for live RGB."""
        binding = apply_portable_state(self.model, data, state, mapping)
        return self.capture(data, frame_identity=frame_identity, expected_binding=binding)

    def __init__(self, model, target_body_name, r3, uncertainty: BoundaryUncertainty):
        if not hasattr(r3, "helper_provenance"):
            raise SensorDomainError("Explicit published R3 component/helper provenance required")
        self.model, self.r3, self.uncertainty = model, r3, uncertainty
        self.camera_id = model.camera("wrist_cam").id
        self.target_body_id = model.body(target_body_name).id
        self.target_body_name = target_body_name
        if int(model.nmocap) or int(model.cam_mode[self.camera_id]) != 0:
            raise SensorDomainError("Fixed attached camera/no mocap scope only")
        self.vertices = {}
        for geom in range(model.ngeom):
            if int(model.geom_bodyid[geom]) != self.target_body_id:
                continue
            if int(model.geom_group[geom]) > 2 or float(model.geom_rgba[geom, 3]) <= 0:
                raise SensorDomainError("Actual target geometry is render-hidden; no silent visual-twin mutation")
            kind = int(model.geom_type[geom])
            if kind == 7:
                mesh = int(model.geom_dataid[geom])
                start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                values = model.mesh_vert[start:start+count].tolist()
            elif kind == 6:
                size = model.geom_size[geom].tolist()
                values = [[float(signs[i])*size[i] for i in range(3)] for signs in itertools.product((-1, 1), repeat=3)]
            else:
                raise SensorDomainError(f"Actual target geometry{geom}/type{kind} unsupported; no proxy")
            self.vertices[geom] = [self.vector(v) for v in values]
        if not self.vertices:
            raise SensorDomainError("Actual target geometry required")
        self.local_model_signature = self.model_signature()

    def vector(self, values):
        if type(values) not in (list, tuple) or len(values) != 3 or any(type(v) is not float for v in values):
            raise SensorDomainError("Three literal binary64 operands required")
        # Published bitcopy-backed domain validation, without FP classification
        # of a signaling NaN or any caller/global fenv/error-policy manipulation.
        self.r3(values, [0., 0., 0.])
        return tuple(values)

    def model_signature(self):
        model = self.model
        names = ("qpos0", "body_parentid", "body_pos", "body_quat", "body_jntadr", "body_jntnum",
                 "jnt_type", "jnt_qposadr", "jnt_axis", "jnt_pos", "geom_bodyid", "geom_type", "geom_pos", "geom_quat",
                 "geom_size", "geom_dataid", "geom_group", "geom_rgba", "geom_matid", "mat_rgba",
                 "cam_bodyid", "cam_mode", "cam_pos", "cam_quat", "cam_fovy")
        result = {name: _hash(getattr(model, name)) for name in names}
        # Only actual target local vertices are cached; include their source
        # bytes, not a mutable external catalog hash or a proxy target bound.
        for geom in self.vertices:
            if int(model.geom_type[geom]) == 7:
                mesh = int(model.geom_dataid[geom])
                start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                result[f"target_mesh_vertices:{geom}"] = _hash(model.mesh_vert[start:start+count])
        result["actual_clip_extent"] = (float(model.vis.map.znear), float(model.vis.map.zfar), float(model.stat.extent))
        return result

    def calibration(self):
        model, camera = self.model, self.camera_id
        fovy = float(model.cam_fovy[camera])
        self.vector([fovy, 0., 0.])
        if not 0 < fovy < 180:
            raise SensorDomainError("Invalid actual camera field of view")
        focal = (HEIGHT/2)/math.tan(math.radians(fovy)/2)
        near = min(float(model.vis.map.znear*model.stat.extent), .02)
        far = float(model.vis.map.zfar*model.stat.extent)
        if not 0 < near < far or not math.isfinite(focal):
            raise SensorDomainError("Invalid actual clipping/intrinsics")
        return dict(width=WIDTH, height=HEIGHT, fovy_deg=fovy, focal_px=focal, near_m=near, far_m=far,
                    coordinates="OpenGL +Xright,+Yup,+Zback; optical depth=-Z; UVcontinuous from top-left",
                    local_position_m=self.model.cam_pos[camera].tolist(), local_quaternion_wxyz=self.model.cam_quat[camera].tolist())

    def project_point(self, point, origin, basis_columns, focal):
        point = self.vector(point)
        # Ordinary Python binary64 subtraction, then ONE correctly rounded exact
        # three-product sum per component. No BLAS/backend operator is involved.
        relative = [point[i]-origin[i] for i in range(3)]
        xyz = [self.r3(relative, column) for column in basis_columns]
        depth = -xyz[2]
        uv = None
        issue = None
        if depth <= 0:
            issue = "behind_or_on_optical_plane"
        else:
            try:
                candidate = [focal*xyz[0]/depth+WIDTH/2, -focal*xyz[1]/depth+HEIGHT/2]
            except (OverflowError, ZeroDivisionError):
                issue = "projection_numeric_domain_unresolved"
            else:
                if all(math.isfinite(v) for v in candidate): uv = candidate
                else: issue = "projection_numeric_domain_unresolved"
        return dict(camera_xyz_m=xyz, optical_depth_m=depth, uv_px=uv, issue=issue)

    def capture(self, data, *, frame_identity, expected_binding):
        if self.model_signature() != self.local_model_signature:
            raise SensorDomainError("Local source/model geometry or camera changed; construct a new explicit sensor")
        before = data_binding(data)
        if before != expected_binding:
            raise SensorDomainError("Sensor data differs from the explicit current local-FK binding")
        camera_id, target = self.camera_id, self.target_body_id
        origin = self.vector(data.cam_xpos[camera_id].tolist())
        flat = data.cam_xmat[camera_id].tolist()
        basis = [self.vector([flat[i], flat[3+i], flat[6+i]]) for i in range(3)]
        contract = self.calibration()
        center_world = data.xpos[target].tolist()
        center = self.project_point(center_world, origin, basis, contract["focal_px"])
        projected = []
        for geom, vertices in self.vertices.items():
            position = self.vector(data.geom_xpos[geom].tolist())
            rotation = [self.vector(row) for row in data.geom_xmat[geom].reshape(3, 3).tolist()]
            for vertex in vertices:
                # Explicit R3 geom-row dot then binary64 translation addition;
                # retain actual per-geom local FK operands, not canonical ones.
                world = [self.r3(row, vertex)+position[i] for i, row in enumerate(rotation)]
                projected.append(self.project_point(world, origin, basis, contract["focal_px"]))
        margin_z, margin_uv = self.uncertainty.depth_abs_m, self.uncertainty.pixel_abs_px
        def point_flags(points):
            values = []
            if any(abs(p["optical_depth_m"]) <= margin_z for p in points): values.append("optical_plane_uncertainty")
            if any(abs(p["optical_depth_m"]-contract["near_m"]) <= margin_z for p in points): values.append("near_plane_uncertainty")
            if any(abs(p["optical_depth_m"]-contract["far_m"]) <= margin_z for p in points): values.append("far_plane_uncertainty")
            for p in points:
                if p["uv_px"] is None:
                    continue
                u, v = p["uv_px"]
                if min(abs(u), abs(u-WIDTH), abs(v), abs(v-HEIGHT)) <= margin_uv:
                    values.append("image_boundary_uncertainty")
                    break
            return values
        center_flags, geometry_flags = point_flags([center]), point_flags(projected)
        bbox = clipped = None
        if any(p["issue"] for p in projected):
            bounds_status = "projection_domain_requires_clipping_or_visibility_evidence"
            geometry_flags.append("projection_domain_unresolved")
        elif any(p["optical_depth_m"] < contract["near_m"] or p["optical_depth_m"] > contract["far_m"] for p in projected):
            bounds_status = "frustum_crossing_requires_exact_clipping_or_live_segmentation"
            geometry_flags.append("geometry_frustum_crossing")
        elif any(flag in geometry_flags for flag in ("optical_plane_uncertainty", "near_plane_uncertainty", "far_plane_uncertainty")):
            bounds_status = "frustum_boundary_uncertain"
        else:
            bbox = [min(p["uv_px"][0] for p in projected), min(p["uv_px"][1] for p in projected),
                    max(p["uv_px"][0] for p in projected), max(p["uv_px"][1] for p in projected)]
            candidate = [max(0., bbox[0]), max(0., bbox[1]), min(float(WIDTH), bbox[2]), min(float(HEIGHT), bbox[3])]
            if candidate[0] < candidate[2] and candidate[1] < candidate[3]: clipped = candidate
            bounds_status = "unoccluded_geometry_bound_only"
        center_inside = None
        if center["uv_px"] is not None:
            u, v = center["uv_px"]
            center_inside = bool(contract["near_m"] <= center["optical_depth_m"] <= contract["far_m"] and 0 <= u < WIDTH and 0 <= v < HEIGHT)
            if center_flags: center_inside = None  # Center and geometry decisions retain separate uncertainty.
        else:
            center_flags.append("projection_domain_unresolved")
        if before != data_binding(data):
            raise SensorDomainError("Sensor arithmetic mutated actual FK data")
        return dict(schema=SCHEMA, frame_identity=json.loads(json.dumps(frame_identity, sort_keys=True, allow_nan=False)), actual_local_fk_binding=before,
                    compiled_local_numeric_model_signature=dict(self.local_model_signature),
                    camera=dict(**contract, position_m=list(origin), basis_columns=[list(v) for v in basis]),
                    target_body_name=self.target_body_name, target_body_id=target,
                    target_body_origin_world_m=center_world, target_com_world_m=data.xipos[target].tolist(),
                    center_point_semantics="actual target body origin, not mesh centroid or COM", center=center,
                    center_frustum_membership=center_inside,
                    target_vertices=len(projected), target_geoms=len(self.vertices),
                    unoccluded_geometry_bbox_xyxy_px=bbox, image_clipped_geometry_bbox_xyxy_px=clipped,
                    bounds_status=bounds_status,
                    boundary_uncertainty_flags=sorted(set(["center:"+f for f in center_flags]+["geometry:"+f for f in geometry_flags])),
                    decision_uncertainty={"center": sorted(set(center_flags)), "target_geometry": sorted(set(geometry_flags))},
                    uncertainty_annotation={**asdict(self.uncertainty), "qualification":"experimental_not_global_acceptance"},
                    visibility="unresolved_without_actual_occlusion_or_segmentation_evidence",
                    arithmetic="Actual local-FK geom/camera operands; R3 exact product-sum RN64; ordinary Python binary64 subtraction/addition/mul/div as written",
                    R3_helper_provenance=json.loads(json.dumps(self.r3.helper_provenance, sort_keys=True, allow_nan=False)),
                    admitted=False, historical_labels_changed=False, historical_gate_cleared=False)
