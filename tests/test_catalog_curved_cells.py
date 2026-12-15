"""Curved catalog cells (cylinder / annular_tube) for native-contact scenes.

The default (pinned 0.4) path must stay byte-identical and keep refusing curved
cells; only explicit native_contact=True emits them, always contype=0.
"""
import ast
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from so101.rust_demonstrations import (CURVED_SEGMENTS, annular_tube_appearance_mesh, append_catalog_body,
                                       catalog_cell_vertices)

ROOT = Path(__file__).resolve().parents[1]
BASE = "2c47e02b51a6c3b8e5d791486f540ccc60224c88"
POSE = dict(xyz=[0.001, -0.002, 0.003], quat=[0.9238795325, 0, 0, 0.3826834324])
HULL = dict(kind="convex_hull", pose=POSE, vertices_m=[[0, 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, .01], [.01, .01, .01]])
BOX = dict(kind="box", pose=POSE, half_extents_m=[.008, .004, .0008])
CYL = dict(kind="cylinder", pose=POSE, radius_m=.0024, half_length_m=.0008)
TUBE = dict(kind="annular_tube", axis="+Z", pose=POSE, outer_radius_m=.0032, inner_radius_m=.0024,
            half_length_m=.004, end_clip_planes=[])


def part(*shapes):
    return dict(shapes=list(shapes), material=dict(friction=.5),
                inertial=dict(center_of_mass_m=[0, 0, -.004], principal_axes_wxyz=[1, 0, 0, 0],
                              mass_kg=.0014, diagonal_kg_m2=[1e-8, 1e-8, 1e-8]))


def baseline_helpers():
    """The two helpers exactly as on the base commit, compiled from git bytes."""
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE}:src/so101/rust_demonstrations.py"], text=True)
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
             and n.name in ("catalog_cell_vertices", "append_catalog_body")]
    namespace = dict(ET=ET)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "baseline", "exec"), namespace)
    return namespace["catalog_cell_vertices"], namespace["append_catalog_body"]


def emit(function, value, **kwargs):
    root = ET.fromstring("<mujoco><asset/><worldbody/></mujoco>")
    function(root.find("worldbody"), root.find("asset"), "p", value, [.2, .01, .02], [1, 0, 0, 0], **kwargs)
    return root


def test_default_box_and_convex_hull_output_byte_identical_to_base():
    old_vertices, old_append = baseline_helpers()
    value = part(HULL, BOX, HULL)
    assert ET.tostring(emit(append_catalog_body, value)) == ET.tostring(emit(old_append, value))
    for shape in (HULL, BOX):
        assert catalog_cell_vertices(shape).tobytes() == old_vertices(shape).tobytes()


@pytest.mark.parametrize("shape", [CYL, TUBE])
def test_default_path_still_refuses_curved_cells_like_base(shape):
    old_vertices, old_append = baseline_helpers()
    for function in (catalog_cell_vertices, old_vertices):
        with pytest.raises(ValueError, match="unsupported explicit catalog cell"):
            function(shape)
    with pytest.raises(ValueError, match="unsupported explicit catalog cell"):
        emit(append_catalog_body, part(BOX, shape))


def test_native_contact_flag_must_be_explicit_bool():
    with pytest.raises(ValueError, match="explicit bool"):
        emit(append_catalog_body, part(BOX), native_contact=1)


def test_native_contact_emits_exact_cylinder_and_appearance_tube_all_noncontact_and_compiles():
    root = emit(append_catalog_body, part(HULL, BOX, CYL, TUBE), native_contact=True)
    geoms = root.findall(".//geom")
    assert [g.get("type") for g in geoms] == ["mesh", "box", "cylinder", "mesh"]
    assert all(g.get("contype") == g.get("conaffinity") == "0" for g in geoms)
    assert [float(x) for x in geoms[2].get("size").split()] == [.0024, .0008]
    tube_mesh = root.find("asset/mesh[@name='p__solid_3']")
    assert tube_mesh.get("face") is not None
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert model.ngeom == 4 and not model.geom_contype.any() and not model.geom_conaffinity.any()
    assert model.geom_type[2] == mj.mjtGeom.mjGEOM_CYLINDER
    assert model.mesh_facenum[model.geom_dataid[3]] == 8*CURVED_SEGMENTS


def test_native_contact_box_and_hull_differ_only_in_contact_roles():
    default = ET.tostring(emit(append_catalog_body, part(HULL, BOX)))
    native = ET.tostring(emit(append_catalog_body, part(HULL, BOX), native_contact=True))
    assert native == default.replace(b'contype="1" conaffinity="1"', b'contype="0" conaffinity="0"')


def test_tube_mesh_is_closed_hollow_and_within_chordal_error():
    vertices, faces = annular_tube_appearance_mesh(TUBE)
    edges = {}
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edges[(a, b)] = edges.get((a, b), 0)+1
    assert all(edges.get((b, a)) == 1 for (a, b) in edges)  # Closed, consistently oriented.
    radial = np.hypot(vertices[:, 0], vertices[:, 1])
    assert np.allclose(sorted(set(np.round(radial, 9))), [.0024, .0032])  # Bore preserved, not filled.
    chord = .0032*(1-np.cos(np.pi/CURVED_SEGMENTS))
    assert chord < 4e-6
    # Outward orientation: signed volume equals the annulus volume within chordal error.
    v = vertices[faces]
    volume = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()/6
    exact = np.pi*(.0032**2-.0024**2)*.008
    assert volume > 0 and abs(volume-exact)/exact < 1e-2


@pytest.mark.parametrize("shape", [CYL, TUBE])
def test_curved_support_vertices_are_conservative_bounds(shape):
    vertices = catalog_cell_vertices(shape, allow_curved=True)
    outer = shape.get("radius_m", shape.get("outer_radius_m"))
    angles = np.linspace(0, 2*np.pi, 997)
    for a in angles:  # Every true outer-surface direction lies within the polygon support.
        assert (vertices[:, :2] @ [np.cos(a), np.sin(a)]).max() >= outer-1e-15
    assert np.isclose(vertices[:, 2].min(), -shape["half_length_m"]) and np.isclose(vertices[:, 2].max(), shape["half_length_m"])


@pytest.mark.parametrize("change", [dict(axis="+X"), dict(end_clip_planes=[[0, 0, 1, 0]]),
                                    dict(inner_radius_m=.0032), dict(inner_radius_m=0), dict(half_length_m=0)])
def test_unsupported_or_invalid_tubes_rejected(change):
    with pytest.raises(ValueError):
        emit(append_catalog_body, part({**TUBE, **change}), native_contact=True)


@pytest.mark.parametrize("change", [dict(radius_m=0), dict(half_length_m=float("nan"))])
def test_invalid_cylinders_rejected(change):
    with pytest.raises(ValueError):
        emit(append_catalog_body, part({**CYL, **change}), native_contact=True)
