import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from so101.layered_collision import solid_layers
from so101.solid_collision import repair_t_junctions, replace_collision_geometry
from so101.solid_pile_benchmark import pile_xml, seating_check


def box_triangles(low, high):
    points = np.array([[x, y, z] for x in (low[0], high[0])
                       for y in (low[1], high[1]) for z in (low[2], high[2])])
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
             [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
             [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return points[faces]


@pytest.mark.parametrize("scale", [1., .001])
def test_solid_partition_preserves_ring_void_and_volume_at_any_scale(scale):
    triangles = np.concatenate([
        box_triangles([0, 0, 0], [1, 3, 1]), box_triangles([2, 0, 0], [3, 3, 1]),
        box_triangles([1, 0, 0], [2, 1, 1]), box_triangles([1, 2, 0], [2, 3, 1]),
    ]) * scale
    hulls, receipt = solid_layers(triangles)
    assert receipt["exact_prismatic_layers"]
    assert sum(ConvexHull(hull).volume for hull in hulls) == pytest.approx(8 * scale**3)
    cavity = np.array([1.5, 1.5, .5]) * scale
    for hull in hulls:
        planes = ConvexHull(hull).equations
        assert np.any(planes[:, :3] @ cavity + planes[:, 3] > 0)


def test_nonprismatic_shapes_are_explicitly_approximate_and_slice_bounded():
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    triangles = points[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    hulls, receipt = solid_layers(triangles, maximum_slice_height_m=.1)
    assert not receipt["exact_prismatic_layers"]
    assert receipt["layers"] == 10
    assert sum(ConvexHull(hull).volume for hull in hulls) == pytest.approx(1 / 6, abs=.001)


def test_t_junction_split_keeps_original_surface_plane():
    triangles = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]],
                          [[.5, 0, 0], [0, 0, 0], [0, -1, 0]]])
    vertices, faces, report = repair_t_junctions(triangles)
    assert report["split_triangles"] == 1
    assert len(faces) > len(triangles)
    np.testing.assert_array_equal(vertices[:, 2], 0.)


def test_repeated_part_factory_shares_assets_and_preserves_original_inertia():
    root = ET.fromstring("""<mujoco><asset>
      <mesh name="visual_0" vertex="0 0 0 .002 0 0 0 .002 0 0 0 .002"/>
      <mesh name="collision_0" vertex="0 0 0 .002 0 0 0 .002 0 0 0 .002"/>
    </asset><worldbody><body name="piece"><freejoint name="joint"/>
      <inertial pos=".0005 .0005 .0005" mass=".002" diaginertia="1e-8 2e-8 2e-8"/>
      <geom name="visual" type="mesh" mesh="visual_0" contype="0" conaffinity="0"/>
      <geom name="collision" type="mesh" mesh="collision_0" group="3"
            friction=".5 .005 .0001" solref=".005 1"/>
    </body></worldbody></mujoco>""")
    original = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    points = box_triangles([0, 0, 0], [.002, .002, .002]).reshape(-1, 3)
    replace_collision_geometry(root, [np.unique(points, axis=0)])
    repeated = pile_xml(ET.tostring(root, encoding="unicode"), 3)
    model = mujoco.MjModel.from_xml_string(repeated)
    assert model.nmesh == 2
    assert model.njnt == 3
    for index in range(1, 4):
        assert model.body(index).name == f"object_{index - 1:05d}"
        np.testing.assert_array_equal(model.body_mass[index], original.body_mass[1])
        np.testing.assert_array_equal(model.body_inertia[index], original.body_inertia[1])
        np.testing.assert_array_equal(model.body_ipos[index], original.body_ipos[1])
    root.find("worldbody/body").remove(root.find("worldbody/body/inertial"))
    with pytest.raises(ValueError, match="explicit original inertia"):
        replace_collision_geometry(root, [points])


def test_source_stud_seating_uses_polygon_not_its_bounding_cylinder():
    root = ET.fromstring("<mujoco><asset/><worldbody><body name='piece'/></worldbody></mujoco>")
    boxes = [
        ([-.0032, -.0032, -.0096], [-.0024, .0032, -.0016]),
        ([.0024, -.0032, -.0096], [.0032, .0032, -.0016]),
        ([-.0024, -.0032, -.0096], [.0024, -.0024, -.0016]),
        ([-.0024, .0024, -.0096], [.0024, .0032, -.0016]),
        ([-.0032, -.0032, -.0016], [.0032, .0032, 0]),
        ([-.0023, -.0023, 0], [.0023, .0023, .0016]),
    ]
    triangles = np.concatenate([box_triangles(low, high) for low, high in boxes])
    ET.SubElement(root.find("asset"), "mesh", name="visual_0",
                  vertex=" ".join(map(str, triangles.ravel())),
                  face=" ".join(map(str, range(len(triangles) * 3))))
    body = root.find("worldbody/body")
    ET.SubElement(body, "geom", type="mesh", mesh="visual_0", contype="0", conaffinity="0")
    for low, high in boxes:
        low, high = np.array(low), np.array(high)
        ET.SubElement(body, "geom", type="box", pos=" ".join(map(str, (low + high) / 2)),
                      size=" ".join(map(str, (high - low) / 2)))
    result = seating_check(ET.tostring(root, encoding="unicode"))["runs"][-1]
    assert result["seated_within_0_2mm"]
    assert result["roof_blocks_overtravel"]
    assert result["probe_radius_m"] > .0032
