"""Actual visual recovery audit, explicitly narrower than full lift certification."""
import json
from pathlib import Path

import pytest


def test_actual_visual_recovery_preserves_failure_and_scopes_when_requested():
    import os
    location = os.environ.get('LEGO_CAMERA_TEACHER_RECOVERY')
    if not location:
        pytest.skip('set LEGO_CAMERA_TEACHER_RECOVERY for actual image-driven recovery audit')
    from so101.rust_demonstrations import validate_transition, digest
    root=Path(location);parent=root.parent/'attempt-001'
    scene=json.loads((root/'scene.json').read_text())
    qualification=json.loads((root/'qualification-teacher.json').read_text())
    original=json.loads((parent/'qualification-teacher.json').read_text())
    assert original['physical_pass'] is False
    assert scene['continuation_parent']['sha256']==digest(parent/'manifest-teacher-attempt-001.json')
    assert scene['continuation_parent']['reset_performed'] is False
    assert scene['initial_state']['tick']==21000
    rows=[json.loads(line) for line in (root/'combined-parent-recovery-frames.jsonl').read_text().splitlines()]
    previous=None
    for row in rows:
        validate_transition(row,scene['mapping'],previous);previous=row['post']
    assert len(rows)==169 and rows[-1]['post']['tick']==33800
    hold=qualification['hold_scope'];lift=qualification['lift_scope']
    assert hold['physical_pass'] and hold['hold_observed']
    assert hold['metrics']['longest_hold_s']>2.7
    assert hold['metrics']['max_slip_m']<.0002
    assert hold['metrics']['max_lift_m']>.01
    assert not lift['unsupported_lift_verified'] and not qualification['full_task_success']
    assert not qualification['teacher_declared_success'] and not qualification['admitted']
    observer=qualification['whole_scene_final_motion_observer']
    assert observer['settled'] is False and observer['worst_path_m']>.0001
    proof=json.loads((root/'single-part-support-geometry-v2.json').read_text())
    assert proof['other_dynamic_neighbors']==0
    assert proof['minimum_conservative_table_gap_during_final_hold_m']>.009
    assert proof['native_ticks_checked_final_hold']==2400
    assert proof['original_lift_grade_changed'] is False
    audit=json.loads((root/'teacher-observation-audit.json').read_text())
    for observation in audit['observations']:
        for image in observation['images'].values():
            assert digest(root/image['path'])==image['sha256']
    replay=json.loads((root/'combined-recorded-command-replay.json').read_text())
    assert replay['all_pre_post_states_exact'] and replay['transitions']==169
    combined=json.loads((root/'episode-teacher-combined-v2.json').read_text())
    assert combined['executed_decisions']==25
    assert combined['all_actual_transitions']==169 and combined['graded_task_transitions']==154
    assert combined['preparation_transitions']==15
    assert digest(Path(combined['initial_snapshot']['path']))==combined['initial_snapshot']['sha256']
    assert digest(Path(combined['task_start_checkpoint']['snapshot']))==combined['task_start_checkpoint']['sha256']
    assert combined['reset_performed_between_segments'] is False


def test_control_goal_does_not_select_from_object_poses():
    import inspect
    from so101.rust_camera_teacher import _goal
    source=inspect.getsource(_goal)
    assert 'world.poses(' not in source
    assert "model.body('target" not in source
    assert "target_0" not in source
    # Pixel skill is explicitly a caller-selected image pixel, not auto detection.
    assert "arguments['uv_normalized']" in source
