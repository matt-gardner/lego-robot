"""Explicit visual continuation and preflight rejection journaling, no motor ticks."""
import json
from pathlib import Path

import numpy as np
import pytest


def test_continuation_keeps_failed_state_and_journals_rejected_intent_when_requested(tmp_path, monkeypatch):
    import os
    location = os.environ.get('LEGO_CAMERA_TEACHER_ATTEMPT')
    if not location or os.environ.get('LEGO_LM_TEACHER_TEST_EGL') != '1':
        pytest.skip('set actual teacher attempt and software-EGL opt-in for continuation integration')
    from so101.rust_camera_teacher import continue_attempt, act, _load
    from so101.rust_demonstrations import digest
    parent = Path(location); child = tmp_path/'continuation'
    manifest = parent/'manifest-teacher-attempt-001.json'
    result = continue_attempt(parent, child, digest(manifest))
    assert result['tick'] == 21000 and result['time_s'] == 10.5
    assert result['reset_performed'] is False
    metadata = json.loads((child/'scene.json').read_text())
    assert metadata['continuation_parent']['failed_prefix_must_remain_in_population']
    assert metadata['initial_state']['tick'] == 21000
    monkeypatch.setattr('so101.rust_camera_teacher._goal', lambda model,data,world,*args: np.array(world.joints()))
    monkeypatch.setattr('so101.robot_table_clearance.robot_table_clearance', lambda *args: {'minimum_clearance_m': -.001})
    with pytest.raises(ValueError, match='no motion executed'):
        act(child, 'observation-000', 'cartesian_delta', {'delta_world_m':[0,0,-.001],
            'observed_aux_frames':['observation-000-side-contact']}, 'Synthetic negative preflight fixture only')
    rejected = json.loads((child/'decision-001/result.json').read_text())
    assert rejected['status'] == 'rejected_before_motion'
    assert rejected['native_ticks_executed'] == 0 and rejected['tick'] == 21000
    assert (child/'decision-001/decision.json').exists()
    assert not (child/'decision-001/frames.jsonl').exists()
    with pytest.raises(ValueError, match='preserve it and stop'):
        _load(child)
