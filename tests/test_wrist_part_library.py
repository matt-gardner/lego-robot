"""CPU checks of the wrist renderer's part library."""
import numpy as np
import pytest

pytest.importorskip('mitsuba')
from so101.dense_planar_print import SUPPORTED
from so101.wrist_renderer import PartLibrary


def test_a_printed_part_can_be_a_labelled_target():
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    solid, printed = corners[[0, 1, 2, 1, 2, 3, 0, 1, 4]].reshape(-1, 3, 3), corners[[5, 6, 7]].reshape(-1, 3, 3)

    class Ldraw:
        def part(self, name, frame):
            assert name not in SUPPORTED, 'the plain reader rejects texture maps'
            return np.concatenate([solid, printed]), None

    library = PartLibrary.__new__(PartLibrary)
    library.ldraw, library.hulls = Ldraw(), {}
    library._printed = lambda name, frame: (solid, None, printed, None)
    for name in (sorted(SUPPORTED)[0], 'plain'):
        assert {tuple(v) for v in library.hull(dict(part_id=name, frame={}))} == {tuple(v) for v in corners}
