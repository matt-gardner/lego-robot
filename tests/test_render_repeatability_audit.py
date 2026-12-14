import numpy as np
import mujoco as mj
import pytest

from so101.camera_geometry_audit import GeometryAudit
from so101.render_repeatability_audit import ReferenceScene, image_metrics, primary_pixels, target_roi


def test_image_ceiling_is_explicit_and_any_violation_falsifies():
    a = np.zeros((240, 320, 3), dtype=np.uint8)
    b = a.copy()
    b.reshape(-1)[:14] = 1  # MSE14/(230400*65025) <1e-9.
    assert image_metrics(a, b)["within_experimental_ceiling"]
    b.reshape(-1)[:15] = 1  # Already exceeds normalized-MSE1e-9.
    assert not image_metrics(a, b)["within_experimental_ceiling"]
    b[:] = a
    b[0, 0, 0] = 2
    assert not image_metrics(a, b)["within_experimental_ceiling"]


def test_target_region_is_checked_not_hidden_in_whole_frame():
    a = np.zeros((240, 320, 3), dtype=np.uint8)
    b = a.copy()
    b[100, 100, 0] = 1
    assert image_metrics(a, b)["within_experimental_ceiling"]
    assert not image_metrics(a, b, [95, 95, 105, 105])["within_experimental_ceiling"]
    assert image_metrics(a, a, [95, 95, 105, 105])["exact_bytes"]


@pytest.mark.parametrize("roi", [[0, 0, 0, 2], [-1, 0, 2, 2], [0, 0, 321, 240]])
def test_bad_roi_fails_closed(roi):
    a = np.zeros((240, 320, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        image_metrics(a, a, roi)


def test_wrong_stale_images_fail_without_loading_a_file():
    a = np.zeros((240, 320, 3), dtype=np.uint8)
    b = a.copy()
    b[80:120, 80:120] = 60
    assert not image_metrics(a, b)["within_experimental_ceiling"]


@pytest.mark.parametrize("geom,distance", [
    ('<geom type="plane" pos="0 0 -1" size="1 1 .01"/>', 1.),
    ('<geom type="sphere" pos="0 0 -1" size=".1"/>', .9),
    ('<geom type="box" pos="0 0 -1" size=".1 .2 .3"/>', .7),
    ('<geom type="cylinder" pos="0 0 -1" size=".1 .2"/>', .8),
])
def test_analytic_primary_intersections_no_tessellation_proxy(geom, distance):
    pytest.importorskip("mpmath")
    model = mj.MjModel.from_xml_string(f'<mujoco><worldbody>{geom}</worldbody></mujoco>')
    reference = GeometryAudit()
    independent = reference.forward(model, [])
    scene = ReferenceScene(model, independent, dict(key_origin=[10, 10, 10], key_half_size=.1), reference)
    hit = scene.intersect(np.array([0., 0, 0]), np.array([0., 0, -1]), .01, 20.)
    assert hit["geom_id"] == 0
    assert hit["distance_m"] == pytest.approx(distance)


def test_pixel_population_is_frozen_grid_plus_target_grid():
    a = primary_pixels([100, 80, 120, 100])
    assert len(a) == 18
    assert a[:9] == primary_pixels([200, 80, 220, 100])[:9]
    assert a[9:] != primary_pixels([200, 80, 220, 100])[9:]
