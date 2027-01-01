"""Studs and tubes are told by the measures all pieces share."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / 'experiments/planner_takeover'))

import rulers


def cylinder(radius):
    return dict(kind='cylinder', radius_m=radius, half_length_m=.0008)


def ring(radius):
    return dict(kind='annular_tube', outer_radius_m=radius, inner_radius_m=radius - .0008, half_length_m=.0008)


def test_kinds():
    assert [rulers.kind_of(shape) for shape in (cylinder(.0024), ring(.0024), ring(.0032), cylinder(.0016), cylinder(.004), dict(kind='box'))] == ['stud', 'stud', 'tube', 'tube', None, None]


def test_one_stud_is_no_ruler():
    assert not rulers.has_ruler(json.dumps(dict(shapes=[cylinder(.0024), dict(kind='box')])))
    assert rulers.has_ruler(json.dumps(dict(shapes=[cylinder(.0024), cylinder(.0024)])))


def test_ruler_needs_two_of_a_kind():
    assert not rulers.is_ruler(dict(studs_clear=1, tubes_clear=1))
    assert rulers.is_ruler(dict(studs_clear=0, tubes_clear=2))
