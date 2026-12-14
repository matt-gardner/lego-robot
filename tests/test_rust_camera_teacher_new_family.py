"""Audit the actual new square-brick task without promoting counterfactual data."""
import json
from pathlib import Path

import pytest


def test_actual_new_family_record_when_requested():
    import os
    location=os.environ.get('LEGO_CAMERA_TEACHER_NEW_FAMILY')
    if not location:pytest.skip('set LEGO_CAMERA_TEACHER_NEW_FAMILY for actual new-family audit')
    from so101.rust_demonstrations import validate_transition,digest
    root=Path(location);scene=json.loads((root/'scene.json').read_text())
    episode=json.loads((root/'episode-teacher.json').read_text());q=json.loads((root/'qualification-teacher.json').read_text())
    assert scene['source_part_id']=='3005' and scene['frozen_family_split']=='validation'
    assert scene['family_id']=='2f9ddc598589ebabc307c32156780f8f185ee648a0e0db645d76a79606a545e5'
    assert scene['initial_state']['tick']==0 and scene['scripted_trajectory_replay'] is False
    rows=[json.loads(line) for line in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    previous=None
    for row in rows:validate_transition(row,scene['mapping'],previous);previous=row['post']
    assert len(rows)==113 and rows[-1]['post']['tick']==22600
    assert episode['executed_teacher_decisions']==16 and episode['rejected_requests']==0
    assert episode['preparation_transitions']==15 and episode['graded_task_transitions']==98
    assert q['hold_scope']['physical_pass'] and q['hold_scope']['metrics']['longest_hold_s']>2.7
    assert q['hold_scope']['metrics']['max_slip_m']<.00005
    assert q['hold_scope']['metrics']['max_lift_m']>.011
    assert q['lift_scope']['physical_pass'] is False and q['full_task_success'] is False
    assert q['whole_scene_final_motion_observer']['settled'] is False  # Historical producer-ramp outcome retained.
    assert not q['teacher_declared_success'] and not q['admitted']
    proof=json.loads((root/'single-part-air-gap-contact-evidence.json').read_text())
    assert proof['final_exact_cell_table_clearance_m']>.010
    assert proof['minimum_conservative_table_gap_m']>.009
    assert proof['native_ticks_checked_final_hold']==2400 and proof['other_dynamic_neighbors']==0
    assert not proof['current_pile_static_contacts'] and not proof['nonjaw_or_other_arm_contacts']
    assert not proof['current_self_contacts'] and not proof['nonzero_cached_raw_support_impulses']
    assert proof['original_lift_grade_changed'] is False
    audit=json.loads((root/'teacher-observation-audit.json').read_text())
    assert audit['initial_images_before_any_motion'] and audit['observation_count']==17
    for observation in audit['observations']:
        for image in observation['images'].values():assert digest(root/image['path'])==image['sha256']
    replay=json.loads((root/'recorded-command-replay.json').read_text())
    assert replay['all_pre_post_states_exact'] and replay['transitions']==113
