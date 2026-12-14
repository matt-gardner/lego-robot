"""Fail-closed compiled body-gravity-compensation admission and atomicity tests.

Only finite zero is supported. Real arm/free-body nonzero XMLs must reject
before native World construction. Nonfinite compiler-output fixtures test the
same admission boundary, never inject a native physics state or call mj_step.
Pre-fix accepted witnesses live in a separate immutable characterization handoff.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import legophys._native as native
import legophys.mjcf_scene as decoder

from check_api import state


NATIVE = 'aebdbe97a99ee6311a496572d21b34f983d6e38ab5ded613b09f59e5da4a183f'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def source(root):
    episode = json.loads((root/'episode-teacher.json').read_text())
    path = root/'model.xml'
    expected = episode['scene']['xml_sha256']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    assets = Path(episode['scene']['assets'][0]['path']).parent.resolve()
    tree = ET.parse(path)
    tree.find('compiler').set('meshdir', str(assets))
    initial = episode['initial_state']
    q = np.asarray(initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], []), dtype=float)
    return episode, path, assets, tree, q


def compile_tree(tree):
    return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))


def cache(world):
    return dict(pile=world.cached_pile_contact_geometry(), arm=world.arm_contacts(),
                self_contacts=world.self_contacts(), methods=world.solver_contact_methods())


def check(root, actual_roots, output):
    native_sha = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert native_sha == NATIVE
    episode, path, assets, tree, q = source(root)
    original_q, original_xml = q.copy(), path.read_bytes()
    defaults, rejections = [], []
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')) as forbidden:
        for current in [root, *actual_roots]:
            _, current_path, current_assets, current_tree, current_q = source(current)
            model = compile_tree(current_tree)
            assert np.isfinite(model.body_gravcomp).all()
            assert np.all(model.body_gravcomp == 0)
            admitted, names, _, _ = decoder.load(current_path, current_assets, current_q)
            assert len(admitted.poses()) == len(names) > 0
            defaults.append(dict(path=str(current_path), xml_sha256=hashlib.sha256(current_path.read_bytes()).hexdigest(),
                compiled_body_count=model.nbody, all_body_gravcomp_finite_zero=True,
                fresh_admission_passed=True, previous_qualification_relabelled=False))
        live, _, _, _ = decoder.load(path, assets, q)
        live.configure_impulse_ledger()
        live.control(q[:6].tolist())
        first_peak = live.step(200)  # Existing unmodified teacher warm-contact control.
        before_state, before_cache = state(live), cache(live)
        assert before_cache['pile'], 'atomicity requires a genuinely populated contact cache'
        before_observer, snapshot = live.impulse_ledger(), live.save()  # THIS exact build, never restored.
        def unchanged():
            np.testing.assert_array_equal(q, original_q)
            assert path.read_bytes() == original_xml
            assert state(live) == before_state and cache(live) == before_cache
            assert live.impulse_ledger() == before_observer and live.save() == snapshot
        class NeverNative:
            @staticmethod
            def from_compiled(*args, **kwargs):
                raise AssertionError('unsupported compensation reached native World construction')
        def reject(call, body, name, value, kind):
            try:
                call()
            except ValueError as error:
                message = str(error)
                assert 'unsupported compiled body gravity compensation' in message
                assert f'body_id={body}' in message and f'name={name!r}' in message
                assert f'gravcomp={value!r}' in message
                rejections.append(dict(kind=kind, body_id=body, name=name, value_repr=repr(value), error=message,
                                       before_native_world=True, live_world_cache_observer_unchanged=True))
            else:
                raise AssertionError(f'unsupported gravcomp accepted: {name}={value!r}')
            unchanged()
        baseline_model = compile_tree(tree)
        assert baseline_model.njnt > 6
        dynamic_body = int(baseline_model.jnt_bodyid[6])
        dynamic_name = baseline_model.body(dynamic_body).name
        assert baseline_model.jnt_type[6] == mj.mjtJoint.mjJNT_FREE
        with TemporaryDirectory() as temp:
            for name in ('upper_arm', dynamic_name):
                changed = deepcopy(tree)
                changed.find(f".//body[@name='{name}']").set('gravcomp', '1')
                model = compile_tree(changed)
                body = model.body(name).id
                assert model.body_gravcomp[body] == 1.
                assert np.count_nonzero(model.body_gravcomp) == 1
                for field in ('body_mass', 'body_ipos', 'body_iquat', 'body_inertia',
                              'dof_damping', 'dof_armature', 'geom_pos', 'geom_quat', 'geom_size'):
                    np.testing.assert_array_equal(getattr(model, field), getattr(baseline_model, field))
                negative = Path(temp)/(name+'-gravcomp1.xml')
                changed.write(negative)
                contents = negative.read_bytes()
                with patch.object(decoder, 'World', NeverNative):
                    reject(lambda: decoder.load(negative, assets, q), body, name, 1., 'real_XML_nonzero')
                assert negative.read_bytes() == contents
        # Compile-output-only nonfinite fixtures: these arrays never reach or
        # modify a native World. A compiler stub returns the otherwise real model.
        for value in (float('nan'), float('inf'), -float('inf')):
            model = compile_tree(tree)
            body = model.body('upper_arm').id
            model.body_gravcomp[body] = value
            class CompilerOutput:
                @staticmethod
                def from_xml_string(*args, **kwargs):
                    return model
            with patch.object(decoder.mj, 'MjModel', CompilerOutput):
                with patch.object(decoder, 'World', NeverNative):
                    reject(lambda: decoder.load(path, assets, q), body, 'upper_arm', value,
                           'nonfinite_compiled_field_no_native_state_injection')
        unchanged()
        second_peak = live.step(1)
        interval = live.impulse_ledger()['last_native_interval']
        assert (interval['pre_tick'], interval['post_tick']) == (200, 201)
        assert interval['body_velocity_impulses_complete']
        positive_digest = digest((before_state, first_peak, state(live), second_peak))
        forbidden.assert_not_called()
    result = dict(kind='guard-only finite-zero compiled body gravity compensation admission',
        native_sha256=native_sha, decoder_sha256=hashlib.sha256(Path(decoder.__file__).read_bytes()).hexdigest(),
        defaults=defaults, rejections=rejections, rejected_cases=len(rejections),
        positive_warm_continuation_digest=positive_digest, warmup_ticks=200, resumed_native_interval=[200, 201],
        populated_cached_pile_rows=len(before_cache['pile']), input_xml_qpos_and_live_world_cache_observer_unchanged=True,
        no_native_world_for_unsupported_compensation=True, mj_step_forbidden=True,
        foreign_snapshot_input=False, compensation_forces_implemented=False,
        native_gravity_bias_settings_or_grader_flags_changed=False,
        pre_fix_witnesses_preserved_separately=True, previous_qualification_relabelled=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--actual-root', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.teacher_root, args.actual_root, args.output)
