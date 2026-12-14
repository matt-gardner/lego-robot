"""Image-driven teacher guard/provenance checks; no success inferred from intent."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from so101.rust_camera_teacher import _goal


def test_hold_and_arm_skills_preserve_commanded_pinch_not_relaxed_encoder():
    world = SimpleNamespace(joints=lambda: [0., 0., 0., 0., 0., .05])
    command = [0., 0., 0., 0., 0., -.12]
    result = _goal(None, None, world, 'hold', {}, {}, command)
    assert result[-1] == -.12
    model = SimpleNamespace(jnt_range=np.array([[-2., 2.]]*6))
    result = _goal(model, None, world, 'gripper', {'delta_rad': .10}, {}, command)
    assert result[-1] == pytest.approx(-.02)


def test_teacher_closure_is_bounded_before_any_motion():
    world = SimpleNamespace(joints=lambda: [0.]*6)
    model = SimpleNamespace(jnt_range=np.array([[-.17, 1.74]]*6))
    with pytest.raises(ValueError, match='limited to0.25rad'):
        _goal(model, None, world, 'gripper', {'delta_rad': -.30}, {})
    with pytest.raises(ValueError, match='outside unchanged limits'):
        _goal(model, None, world, 'gripper', {'delta_rad': -.10}, {}, [0,0,0,0,0,-.12])


def test_wrist_attitude_correction_is_bounded_before_ik_or_motion():
    world=SimpleNamespace(joints=lambda:[0.]*6)
    model=SimpleNamespace(geom=lambda name:SimpleNamespace(id=0 if name.endswith('2') else 1),
                          body=lambda name:SimpleNamespace(id=0))
    data=SimpleNamespace(geom_xpos=np.array([[0.,0.,.1],[0.,0.,.1]]),xmat=np.eye(3).reshape(1,9))
    for axis,angle in (([0,1,0],.11),([0,2,0],.05)):
        with pytest.raises(ValueError,match='limited to0.10rad'):
            _goal(model,data,world,'rotate_wrist',{'local_axis':axis,'angle_rad':angle},{})


def test_actual_failed_teacher_record_when_requested():
    import os
    location = os.environ.get('LEGO_CAMERA_TEACHER_ATTEMPT')
    if not location:
        pytest.skip('set LEGO_CAMERA_TEACHER_ATTEMPT for the actual image-driven attempt audit')
    from so101.rust_demonstrations import validate_transition, digest
    root = Path(location)
    episode = json.loads((root/'episode-teacher.json').read_text())
    qualification = json.loads((root/'qualification-teacher.json').read_text())
    observations = json.loads((root/'teacher-observation-audit.json').read_text())
    rows = [json.loads(line) for line in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    previous = None
    for row in rows:
        validate_transition(row, episode['mapping'], previous)
        previous = row['post']
    assert len(rows) == 105 and rows[-1]['post']['tick'] == 21000
    assert episode['executed_decisions'] == 16 and episode['rejected_requests'] == 1
    assert not qualification['physical_pass'] and not qualification['hold_observed']
    assert not qualification['teacher_success_claim'] and not episode['admitted']
    assert qualification['metrics']['bilateral_contact_frames'] == 0
    assert observations['initial_camera_image_before_any_physics_tick']
    for observation in observations['observations']:
        for image in observation['images'].values():
            assert digest(root/image['path']) == image['sha256']
    rejected = json.loads((root/'rejected-decision-017.json').read_text())
    assert rejected['native_tick_before'] == rejected['native_tick_after'] == 21000
    assert rejected['status'] == 'rejected_before_motion'


def test_stopped_teacher_attempt_cannot_silently_continue_when_requested():
    import os
    location = os.environ.get('LEGO_CAMERA_TEACHER_ATTEMPT')
    if not location:
        pytest.skip('set LEGO_CAMERA_TEACHER_ATTEMPT for a stopped-attempt guard')
    from so101.rust_camera_teacher import _load
    with pytest.raises(ValueError, match='preserve it and stop'):
        _load(Path(location))
