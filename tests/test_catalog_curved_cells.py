"""Native-contact curved catalog cells; rust_demonstrations.py must stay byte-identical."""
import hashlib
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from so101 import catalog_curved_cells as ccc
from so101.rust_demonstrations import append_catalog_body, catalog_cell_vertices

ROOT = Path(__file__).resolve().parents[1]
BASE = "2c47e02b51a6c3b8e5d791486f540ccc60224c88"
POSE = dict(xyz=[0.001, -0.002, 0.003], quat=[0.9238795325, 0, 0, 0.3826834324])
IDENT = dict(xyz=[0., 0., 0.], quat=[1., 0., 0., 0.])
HULL = dict(kind="convex_hull", pose=POSE, vertices_m=[[0, 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, .01], [.01, .01, .01]])
BOX = dict(kind="box", pose=POSE, half_extents_m=[.008, .004, .0008])
CYL = dict(kind="cylinder", pose=POSE, radius_m=.0024, half_length_m=.0008)
TUBE = dict(kind="annular_tube", axis="+Z", pose=POSE, outer_radius_m=.0032, inner_radius_m=.0024,
            half_length_m=.004, end_clip_planes=[])
# Real clipped slope cell (rust-catalog-v2 current-review-268/3298.build.json).
SLOPE_TUBE = {"kind": "annular_tube", "axis": "+Z", "pose": {"xyz": [0.0, -0.004, -0.0054], "quat": [0.0, 1.0, 0.0, 0.0]},
              "outer_radius_m": 0.0032, "inner_radius_m": 0.0024, "half_length_m": 0.004200000000000001,
              "end_clip_planes": [{"normal": [-0.0, 0.0, 1.0], "offset_m": -0.0016},
                                  {"normal": [-0.0, -0.447213595, 0.894427191], "offset_m": 0.00035777087378767995}]}


def part(*shapes):
    return dict(shapes=list(shapes), material=dict(friction=.5),
                inertial=dict(center_of_mass_m=[0, 0, -.004], principal_axes_wxyz=[1, 0, 0, 0],
                              mass_kg=.0014, diagonal_kg_m2=[1e-8, 1e-8, 1e-8]))


def emit(function, value):
    root = ET.fromstring("<mujoco><asset/><worldbody/></mujoco>")
    function(root.find("worldbody"), root.find("asset"), "p", value, [.2, .01, .02], [1, 0, 0, 0])
    return root


def reference_volume(shape, samples=400_000, seed=0):
    """Independent Monte-Carlo volume in the PART frame (no mesh code involved)."""
    outer, inner, half = ccc.curved_dimensions(shape)
    rng = np.random.default_rng(seed)
    local = rng.uniform([-outer, -outer, -half], [outer, outer, half], size=(samples, 3))
    r = np.hypot(local[:, 0], local[:, 1])
    inside = (r <= outer) & (r >= inner)
    world = local @ ccc._rotation(shape["pose"]["quat"]).T + shape["pose"]["xyz"]
    for plane in shape.get("end_clip_planes") or []:
        inside &= world @ np.asarray(plane["normal"]) <= plane["offset_m"]
    return inside.mean()*(2*outer)**2*2*half


def test_merge_cells_modes_compile_and_reduce_geoms():
    value = part(HULL, BOX, CYL, TUBE, SLOPE_TUBE)
    per = emit(ccc.append_native_catalog_body, value).findall(".//geom")
    def run(mode):
        root = ET.fromstring("<mujoco><asset/><worldbody/></mujoco>")
        ccc.append_native_catalog_body(root.find("worldbody"), root.find("asset"), "p", value,
                                       [.2, .01, .02], [1, 0, 0, 0], merge_cells=mode)
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        assert not model.geom_contype.any() and not model.geom_conaffinity.any()
        return model
    merged, merged_all = run(True), run("all")
    assert len(per) == 5 and merged.ngeom == 2 and merged_all.ngeom == 1
    assert sorted(merged.geom_type.tolist()) == sorted([int(mj.mjtGeom.mjGEOM_MESH), int(mj.mjtGeom.mjGEOM_CYLINDER)])
    with pytest.raises(ValueError):
        run(1)


def test_merged_part_mesh_volume_matches_cells():
    value = part(BOX, {**CYL, "pose": IDENT})
    vertices, _ = ccc.merged_part_mesh(value)
    tri = vertices.reshape(-1, 3, 3)
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()/6
    exact = 8*.008*.004*.0008 + math.pi*.0024**2*.0016
    assert abs(volume-exact)/exact < 2e-3


def test_rust_demonstrations_source_is_byte_identical_to_base():
    base = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE}:src/so101/rust_demonstrations.py"])
    current = (ROOT/"src/so101/rust_demonstrations.py").read_bytes()
    assert hashlib.sha256(current).hexdigest() == hashlib.sha256(base).hexdigest()


@pytest.mark.parametrize("shape", [CYL, TUBE, SLOPE_TUBE])
def test_pinned_path_still_refuses_curved_cells(shape):
    with pytest.raises(ValueError, match="unsupported explicit catalog cell"):
        catalog_cell_vertices(shape)
    with pytest.raises(ValueError, match="unsupported explicit catalog cell"):
        emit(append_catalog_body, part(BOX, shape))


def test_native_box_and_hull_identical_to_pinned_except_contact_roles():
    pinned = ET.tostring(emit(append_catalog_body, part(HULL, BOX, HULL)))
    native = ET.tostring(emit(ccc.append_native_catalog_body, part(HULL, BOX, HULL)))
    assert native == pinned.replace(b'contype="1" conaffinity="1"', b'contype="0" conaffinity="0"')
    for shape in (HULL, BOX):
        assert ccc.support_vertices(shape).tobytes() == catalog_cell_vertices(shape).tobytes()


def test_native_scene_exact_cylinder_tube_and_clipped_mesh_all_noncontact_and_compiles():
    root = emit(ccc.append_native_catalog_body, part(HULL, BOX, CYL, TUBE, SLOPE_TUBE, {**CYL, "end_clip_planes": [
        {"normal": [0, 0, 1], "offset_m": .003}]}))
    geoms = root.findall(".//geom")
    assert [g.get("type") for g in geoms] == ["mesh", "box", "cylinder", "mesh", "mesh", "mesh"]
    assert all(g.get("contype") == g.get("conaffinity") == "0" for g in geoms)
    assert [float(x) for x in geoms[2].get("size").split()] == [.0024, .0008]
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert model.ngeom == 6 and not model.geom_contype.any() and not model.geom_conaffinity.any()
    assert model.geom_type[2] == mj.mjtGeom.mjGEOM_CYLINDER


def test_unclipped_tube_closed_hollow_volume_and_chordal_error():
    vertices, faces = ccc.unclipped_tube_mesh(TUBE)
    edges = {}
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edges[(a, b)] = edges.get((a, b), 0)+1
    assert all(edges.get((b, a)) == 1 for (a, b) in edges)
    assert np.allclose(sorted(set(np.round(np.hypot(vertices[:, 0], vertices[:, 1]), 9))), [.0024, .0032])
    exact = math.pi*(.0032**2-.0024**2)*.008
    assert abs(ccc.mesh_volume(vertices, faces)-exact)/exact < 1e-2
    assert .0032*(1-math.cos(math.pi/ccc.CURVED_SEGMENTS)) < 4e-6


def test_single_axial_clip_matches_analytic_volume():
    # Shape-local == part frame; keep z <= 0.001 of a tube spanning [-0.004, 0.004].
    shape = {**TUBE, "pose": IDENT, "end_clip_planes": [{"normal": [0, 0, 1], "offset_m": .001}]}
    analytic = math.pi*(.0032**2-.0024**2)*(.001+.004)
    polygon = analytic*ccc.CURVED_SEGMENTS/(2*math.pi)*math.sin(2*math.pi/ccc.CURVED_SEGMENTS)  # inscribed 64-gon
    volume = ccc.mesh_volume(*ccc.clipped_curved_mesh(shape))
    assert abs(volume-polygon)/polygon < 1e-9 and abs(volume-analytic)/analytic < 2e-3


@pytest.mark.parametrize("shape", [SLOPE_TUBE,
    {**CYL, "pose": POSE, "end_clip_planes": [{"normal": [0, .6, .8], "offset_m": .0025}]},
    {**TUBE, "pose": POSE, "end_clip_planes": [{"normal": list(np.array([.3, -.2, .9])/np.linalg.norm([.3, -.2, .9])), "offset_m": .004},
                                               {"normal": [0, 0, -1], "offset_m": -.0005}]}])
def test_clipped_volume_matches_independent_monte_carlo_reference(shape):
    volume = ccc.mesh_volume(*ccc.clipped_curved_mesh(shape))
    reference = reference_volume(shape)
    full = ccc.mesh_volume(*ccc.clipped_curved_mesh({**shape, "end_clip_planes": [{"normal": [0, 0, 1], "offset_m": 1.}]}))
    assert 0 < volume < full
    assert abs(volume-reference)/reference < .02


def test_slope_clip_plane_convention_part_frame_keep_below():
    vertices, _ = ccc.clipped_curved_mesh(SLOPE_TUBE)
    world = vertices @ ccc._rotation(SLOPE_TUBE["pose"]["quat"]).T + SLOPE_TUBE["pose"]["xyz"]
    for plane in SLOPE_TUBE["end_clip_planes"]:
        assert (world @ np.asarray(plane["normal"]) <= plane["offset_m"]+1e-12).all()


def test_fully_clipped_cell_rejected():
    with pytest.raises(ValueError, match="remove the whole"):
        ccc.clipped_curved_mesh({**TUBE, "end_clip_planes": [{"normal": [0, 0, 1], "offset_m": -1.}]})


@pytest.mark.parametrize("shape", [CYL, TUBE, SLOPE_TUBE])
def test_curved_support_vertices_are_conservative_bounds(shape):
    vertices = ccc.support_vertices(shape)
    outer, _, half = ccc.curved_dimensions(shape)
    for a in np.linspace(0, 2*np.pi, 997):
        assert (vertices[:, :2] @ [math.cos(a), math.sin(a)]).max() >= outer-1e-15
    assert np.isclose(vertices[:, 2].min(), -half) and np.isclose(vertices[:, 2].max(), half)


@pytest.mark.parametrize("change", [dict(axis="+X"), dict(inner_radius_m=.0032), dict(inner_radius_m=0),
                                    dict(half_length_m=0), dict(end_clip_planes=[{"normal": [0, 0, 0], "offset_m": 0}]),
                                    dict(end_clip_planes=[{"normal": [0, 0, 2], "offset_m": 0}]),
                                    dict(end_clip_planes=[{"normal": [0, 0, 1+1e-7], "offset_m": 0}]),
                                    dict(end_clip_planes=[{"normal": [0, 0, 1], "offset_m": 0}]*3)])
def test_invalid_tubes_rejected(change):
    with pytest.raises(ValueError):
        emit(ccc.append_native_catalog_body, part({**TUBE, **change}))


@pytest.mark.parametrize("change", [dict(radius_m=0), dict(half_length_m=float("nan"))])
def test_invalid_cylinders_rejected(change):
    with pytest.raises(ValueError):
        emit(ccc.append_native_catalog_body, part({**CYL, **change}))
