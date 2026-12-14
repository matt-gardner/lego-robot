"""Arm-only/zero-free-body boundaries must reject, not claim supported dynamics.

Fresh positive canonical XML is the neighboring supported control. The high-level
MJCF decoder and direct native descriptor have separate fail-closed guards.
Constructor failures must not mutate an existing world's physical/ledger state.
No native/source settings or solver changes; MuJoCo dynamics is forbidden.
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
import legophys._native as native
from legophys import World
import legophys.mjcf_scene as decoder

from check_api import state


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def check(root, native_sha, output, baseline=None, enable_ledger=False):
    actual = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert actual == native_sha
    episode = json.loads((root/'episode-teacher.json').read_text())
    initial = episode['initial_state']
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    assets = Path(episode['scene']['assets'][0]['path']).parent
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    captured = {}
    class Capture:
        @staticmethod
        def from_compiled(xml, description):
            captured.update(xml=xml, description=json.loads(description))
            return World.from_compiled(xml, description)
    errors = {}
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')) as forbidden:
        with patch.object(decoder, 'World', Capture):
            w, names, _, _ = decoder.load(root/'model.xml', assets, q)
        assert len(names) == len(w.poses()) == 1 and len(w.arm_poses()) == 6
        if enable_ledger:
            w.configure_impulse_ledger()
        w.control(q[:6])
        peak = w.step(1)
        before_state, snapshot = state(w), w.save()  # Same current build only; never restored.
        ledger = w.impulse_ledger() if enable_ledger else None
        def unchanged():
            assert state(w) == before_state and w.save() == snapshot
            if enable_ledger:
                assert w.impulse_ledger() == ledger
        # Low-level native schema must reject even if bypassing Python's decoder.
        bad = deepcopy(captured['description'])
        bad['objects'], bad['body_names'], bad['qpos_offsets'] = [], [], []
        try:
            World.from_compiled(captured['xml'], json.dumps(bad))
        except ValueError as error:
            errors['native_zero_objects'] = str(error)
            assert 'empty pile' in str(error)
        else:
            raise AssertionError('native accepted zero-body compiled world')
        unchanged()
        # A real arm-only XML has six hinges/actuators but no free object joint.
        with TemporaryDirectory() as temp:
            tree = ET.parse(root/'model.xml')
            worldbody = tree.find('worldbody')
            removed = []
            for body in list(worldbody):
                if body.tag == 'body' and any(j.tag == 'freejoint' or
                    (j.tag == 'joint' and j.get('type') == 'free') for j in body.iter()):
                    removed.append(body.get('name'))
                    worldbody.remove(body)
            assert len(removed) == 1, removed
            path = Path(temp)/'arm-only.xml'
            tree.write(path)
            try:
                decoder.load(path, assets, q[:6])
            except ValueError as error:
                errors['decoder_arm_only'] = str(error)
                assert 'six canonical z-axis hinges followed by free objects' in str(error)
            else:
                raise AssertionError('decoder accepted unsupported arm-only world')
        unchanged()
        next_peak = w.step(1)
        positive_digest = digest((before_state, peak, state(w), next_peak))
        if baseline is not None:
            assert errors == baseline['errors']
            assert positive_digest == baseline['positive_two_tick_digest']
        if enable_ledger:
            interval = w.impulse_ledger()['last_native_interval']
            assert (interval['pre_tick'], interval['post_tick']) == (1, 2)
            assert interval['body_velocity_impulses_complete']
        forbidden.assert_not_called()
    result = dict(kind='fresh empty compiled-scene guard boundary characterization',
        native_sha256=actual, ledger_enabled=enable_ledger, errors=errors,
        removed_free_body_names=removed, positive_two_tick_digest=positive_digest,
        existing_world_fail_atomic=True, existing_ledger_fail_atomic=True if enable_ledger else None,
        arm_only_supported=False, zero_object_compiled_supported=False,
        foreign_snapshot_input=False, mj_step_forbidden=True, dynamics_or_settings_changed=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--native-sha', required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--enable-ledger', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.teacher_root, args.native_sha, args.output,
          json.loads(args.baseline.read_text()) if args.baseline else None, args.enable_ledger)
