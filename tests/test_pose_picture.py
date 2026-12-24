"""Pictures of poses: LDraw geometry, and that points are drawn where the picture shows them."""
import os

os.environ.setdefault('MUJOCO_GL', 'egl')  # Before anything imports mujoco.

import numpy as np
import pytest

pytest.importorskip('mujoco')

from so101 import pose_picture
from so101.pose_picture import PosePicture, blend

FRAME = dict(ldraw_to_body=[[1, 0, 0], [0, 0, 1], [0, -1, 0]], metres_per_ldu=.0004)


class Cubes(pose_picture.Shapes):
    """Every part is a cube of 16 mm made of LDraw quads, one of them placed through a sub-file."""

    def __init__(self):
        self.names, self.cache = {}, {}

    def part(self, part):
        half, faces = 20, []
        for axis in range(3):
            for side in (-half, half):
                a, b = np.eye(3)[(axis + 1) % 3] * half, np.eye(3)[(axis + 2) % 3] * half
                corners = [np.eye(3)[axis] * side + x * a + y * b for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                faces.append('4 16 ' + ' '.join(map(str, np.ravel(corners[:: 1 if side > 0 else -1]))))
        return self.read('\n'.join(faces)) * FRAME['metres_per_ldu']


def test_quads_become_triangles_and_a_mirrored_part_keeps_its_outside():
    shapes = Cubes()
    corners = shapes.part({})
    assert corners.shape == (12, 3, 3)
    outward = lambda v: (np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) * v.mean(1)).sum(1) > 0
    assert outward(corners).all()
    shapes.names['parts/cube.dat'] = 'cube'
    shapes.cache['parts/cube.dat'] = corners
    assert outward(shapes.read('1 16 0 0 0 -1 0 0 0 1 0 0 0 1 cube.dat')).all()


def test_points_lie_where_the_picture_shows_the_piece():
    try:
        picture = PosePicture([dict(part_id='a', frame=FRAME)] * 2, [], 1, 320, 240, Cubes())
    except Exception as error:
        pytest.skip(f'no off-screen rendering here: {error}')
    bodies = [[.2, .1, .005, 1, 0, 0, 0], [.23, -.02, .005, 1, 0, 0, 0]]
    links = np.tile([-3., 0, 0, 1, 0, 0, 0], (len(picture.rig['links']), 1))  # Out of the picture.
    picture.look([.2, 0, 0], .5, 60, -40)
    picture.pose(bodies, links)
    image = picture.picture()
    y, x = np.nonzero(picture.which() == picture.target_geom)
    np.testing.assert_allclose(picture.pixels([bodies[1][:3]])[0], [x.mean(), y.mean()], atol=2)
    assert image[int(y.mean()), int(x.mean())].argmax() == 1  # The target is green.
    np.testing.assert_array_equal(blend([image, image]), image)
    picture.close()
