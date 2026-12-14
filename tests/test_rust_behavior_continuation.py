"""Count bookkeeping controls plus optional real same-build continuation fixture."""
import json
from pathlib import Path
import runpy

import pytest

from so101 import rust_behavior_collection as collection
from so101.rust_demonstrations import digest


def test_partial_unjournaled_decision_cannot_be_omitted(tmp_path):
    (tmp_path/'decision-001').mkdir()
    collection.require_journaled_decisions(tmp_path, [dict(decision_id=1, status='completed')])
    (tmp_path/'decision-002').mkdir()
    with pytest.raises(ValueError, match='unjournaled partial decision'):
        collection.require_journaled_decisions(tmp_path, [dict(decision_id=1, status='completed')])


def test_rejected_request_is_not_an_executed_decision(tmp_path, monkeypatch):
    root = tmp_path
    scene = root/'scene.json'
    scene.write_text(json.dumps(dict(mapping={})))
    folder = root/'command-001'
    folder.mkdir()
    record = dict(source_scene_sha256=digest(scene), rubric=collection.RUBRIC,
        first_event=0, command=dict(phrase='view', command_id='test-only'),
        destination_world_m=None, family_id='test-family', split='train')
    (folder/'command.json').write_text(json.dumps(record))
    row = dict(pre=dict(time_s=0.), post=dict(time_s=.1),
        diagnostics=dict(all_native_ticks_checked=True, substep_max_overlap_m=0.,
                         substep_max_static_overlap_m=0.))
    (root/'frames.jsonl').write_text(json.dumps(row)+'\n')
    (root/'fixture-image').write_bytes(b'test-only-non-image-hash-input')
    (root/'observation-001.json').write_text(json.dumps(dict(
        wrist='fixture-image', wrist_sha256=digest(root/'fixture-image'))))
    monkeypatch.setattr(collection, 'events', lambda _: [
        dict(status='completed', frames='frames.jsonl', next_frame_id='observation-001'),
        dict(status='rejected_before_motion', observed_frame_id='observation-001')])
    # This unit isolates bookkeeping; the optional real fixture below verifies
    # actual states/motor commands and the production validator remains unchanged.
    monkeypatch.setattr(collection, 'validate_transition', lambda *args: None)
    monkeypatch.setattr(collection, 'geometry_measurements', lambda *args: dict(
        positions_m=[[0., 0., 0.]]*2, final_visible_box_xyxy=None,
        final_visible_target_pixels=0, camera_translation_m=0.))
    result = collection.finish(root, folder, 'observation-001', 'unit-only rejected request', False)
    qualification = collection.load(folder/'qualification.json')
    assert result['status'] == 'failed'
    assert qualification['requested_decisions'] == 2
    assert qualification['executed_decisions'] == 1
    assert qualification['rejected_decisions'] == 1
    assert qualification['state_action_transitions'] == 1
    assert qualification['consumer']['training_ready_starts'] == 0


def test_actual_render_audit_export_is_exact_and_nonmutating(tmp_path, monkeypatch):
    root = Path('/mnt/dockyard/lego-robot-data/outputs/rust-lm-behavior-v2/seed-101')
    if not (root/'command-001/qualification.json').exists():
        pytest.skip('optional immutable meaningful VIEW fixture not mounted')
    script = Path(__file__).parents[1]/'scripts/export_behavior_render_audit.py'
    output = tmp_path/'render-audit'
    source_paths = [root/'scene.json', root/'command-001/qualification.json']
    before = {str(p): digest(p) for p in source_paths}
    module = runpy.run_path(str(script))
    monkeypatch.setattr('sys.argv', [str(script), '--root', str(root), '--command-folder', str(root/'command-001'),
        '--output', str(output)])
    module['main']()
    record = collection.load(output/'inputs.json')
    assert record['actual_trajectory_rows'] == 60
    assert [s['frame_index'] for s in record['states']] == [0, 30, 60]
    assert [s['state']['tick'] for s in record['states']] == [0, 6000, 12000]
    for selection in record['states']:
        source = selection['source']
        assert digest(Path(source['source_path'])) == source['source_sha256']
        row = json.loads(Path(source['source_path']).read_text().splitlines()[source['local_row']])
        assert selection['state'] == row[selection['endpoint']]
    assert record['review_pngs_are_inputs'] is False
    assert record['grade_or_admission_changed'] is False
    assert record['split'] == 'train'
    assert {str(p): digest(p) for p in source_paths} == before


def test_real_same_state_continuation_preserves_failures_and_previous_command(tmp_path, monkeypatch):
    parent = Path('/mnt/dockyard/lego-robot-data/outputs/rust-lm-behavior-v2/seed-100')
    if not (parent/'command-003/qualification.json').exists():
        pytest.skip('optional immutable real v2 failure fixture not mounted')
    pytest.importorskip('legophys')
    if collection.runtime_identity()['native_sha256'] != collection.NATIVE_SHA:
        pytest.skip('optional fixture requires its exact original04 native binary')
    import mujoco as mj

    def forbidden(*args, **kwargs):
        raise AssertionError('continuation must not advance any dynamics')
    monkeypatch.setattr(mj, 'mj_step', forbidden)
    monkeypatch.setattr(collection, 'observe', lambda *args: None)
    monkeypatch.setattr(collection, 'observe_side', lambda *args: None)
    source_paths = [parent/'scene.json', parent/'teacher-events.jsonl',
                    parent/'command-002/qualification.json', parent/'command-003/qualification.json']
    before = {str(p): digest(p) for p in source_paths}
    target = tmp_path/'continuation'
    result = collection.continue_world(parent, target, digest(parent/'scene.json'))
    new_scene = collection.load(target/'scene.json')
    source_scene = collection.load(parent/'scene.json')
    last = [e for e in collection.events(parent) if 'snapshot' in e][-1]
    last_row = json.loads((parent/last['frames']).read_text().splitlines()[-1])
    assert result['tick'] == last_row['post']['tick'] == 28400
    assert result['reset_performed'] is False
    assert new_scene['initial_state'] == last_row['post']
    assert new_scene['continuation_initial_command'] == last_row['action']['joint_targets_rad']
    assert new_scene['family_id'] == source_scene['family_id']
    assert new_scene['frozen_family_split'] == source_scene['frozen_family_split']
    assert (target/'initial.snapshot04').read_bytes() == (parent/last['snapshot']).read_bytes()
    assert not list(target.glob('command-*'))  # No copied positive or failed prefix windows.
    assert {str(p): digest(p) for p in source_paths} == before
    with pytest.raises(ValueError, match='parent scene changed'):
        collection.continue_world(parent, tmp_path/'bad-parent', '0'*64)
    unsafe = collection.events(parent)
    unsafe[-1] = {**unsafe[-1], 'status': 'halted_unsafe'}
    monkeypatch.setattr(collection, 'events', lambda _: unsafe)
    with pytest.raises(ValueError, match='unsafe/ambiguous parent'):
        collection.continue_world(parent, tmp_path/'unsafe-parent', digest(parent/'scene.json'))
