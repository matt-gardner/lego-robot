"""Experimental adoption guards; no real new-runtime physics execution."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from so101.rust_candidate_collection import validate_build, prepare_run, execute_run
from so101.rust_demonstrations import validate_candidate_context, digest


def context(tmp_path):
    trace = tmp_path/'trace.json'; trace.write_text('{}')
    prerequisites = []
    for scope in ('engine_validation', 'wrist_bridge'):
        path = tmp_path/(scope+'.json'); path.write_text(json.dumps({'scope': scope, 'fixture_only': True}))
        prerequisites.append({'scope': scope, 'path': str(path), 'sha256': digest(path)})
    return trace, {'mode': 'experimental_candidate', 'production_ready': False,
        'expected_runtime': {'package_version': '0.4.0', 'native_sha256': 'expected', 'machine': 'aarch64'},
        'prerequisites': prerequisites, 'allowed_inputs': {str(trace.resolve()): digest(trace)}}


def test_old_runtime_refused_before_any_world_or_step(tmp_path, monkeypatch):
    trace, data = context(tmp_path)
    monkeypatch.setattr('so101.rust_demonstrations.runtime_identity', lambda: {
        'package_version': '0.3.0', 'native_sha256': 'old', 'machine': 'aarch64'})
    with pytest.raises(ValueError, match='runtime identity mismatch'):
        validate_candidate_context(data, trace)


def test_explicit_mode_build_and_input_bindings_required(tmp_path, monkeypatch):
    trace, data = context(tmp_path)
    monkeypatch.setattr('so101.rust_demonstrations.runtime_identity', lambda: data['expected_runtime'])
    validate_candidate_context(data, trace)
    for mutate, message in ((lambda x: x.update(mode='production'), 'explicit experimental'),
                            (lambda x: x.update(production_ready=True), 'explicit experimental'),
                            (lambda x: x['expected_runtime'].update(package_version='0.3.0'), '0.4.0'),
                            (lambda x: x.update(allowed_inputs={}), 'not bound'),
                            (lambda x: x.update(prerequisites=[]), 'missing engine/bridge')):
        bad = deepcopy(data); mutate(bad)
        with pytest.raises(ValueError, match=message):
            validate_candidate_context(bad, trace)
    Path(data['prerequisites'][0]['path']).write_text('changed')
    with pytest.raises(ValueError, match='receipt hash mismatch'):
        validate_candidate_context(data, trace)


def test_wheel_native_version_and_snapshot_identity_are_bound(tmp_path):
    wheel = tmp_path/'fixture.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('legophys/_native.fixture.so', b'fixture native, never executed')
    build = {'package_version': '0.4.0', 'snapshot_abi_hex': b'LEGOPHYS\x00\x04'.hex(),
        'wheel_path': str(wheel), 'wheel_sha256': digest(wheel),
        'native_sha256': hashlib.sha256(b'fixture native, never executed').hexdigest()}
    validate_build(build, installed=False)
    for key, value, message in (('package_version', '0.3.0', '0.4.0'),
                                ('snapshot_abi_hex', b'LEGOPHYS\x00\x03'.hex(), 'snapshot04'),
                                ('native_sha256', 'bad', 'wheel/native')):
        bad = {**build, key: value}
        with pytest.raises(ValueError, match=message):
            validate_build(bad, installed=False)


def test_run_manifest_hash_rejected_before_runtime(tmp_path, monkeypatch):
    path = tmp_path/'run.json'; path.write_text('{}')
    monkeypatch.setattr('so101.rust_candidate_collection.runtime_identity', lambda: pytest.fail('must not inspect runtime'))
    with pytest.raises(ValueError, match='artifact hash mismatch'):
        execute_run(path, 'wrong')


def test_budget_excess_rejected_before_output_creation(tmp_path):
    curriculum = tmp_path/'curriculum.json'
    curriculum.write_text(json.dumps({'physics_rollouts': 0, 'collection_ready': False, 'recipes': []}))
    for frames, seconds in ((121, 60), (120, 61), (0, 60), (120, float('nan'))):
        with pytest.raises(ValueError, match='budget exceeds'):
            prepare_run(curriculum, digest(curriculum), {}, [], tmp_path/'must-not-exist',
                        max_frames=frames, max_wall_s=seconds)
        assert not (tmp_path/'must-not-exist').exists()
