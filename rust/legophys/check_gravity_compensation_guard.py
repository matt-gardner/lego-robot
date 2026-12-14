"""One supported-scene admission probe: nondefault per-body gravity compensation.

Default mode requires rejection. --characterize preserves pre-fix acceptance
without labelling it a passing admission test. MuJoCo is used ONLY to compile
and inspect fields/FK, never to compute/step a reference dynamics trajectory.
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
from legophys.mjcf_scene import load

from check_api import state


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def check(root, native_sha, output, characterize=False, enable_ledger=False):
    actual = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert actual == native_sha
    episode = json.loads((root/'episode-teacher.json').read_text())
    initial = episode['initial_state']
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    assets = Path(episode['scene']['assets'][0]['path']).parent.resolve()
    original = ET.parse(root/'model.xml')
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    original.find('compiler').set('meshdir', str(assets))
    modified = deepcopy(original)
    modified.find(".//body[@name='upper_arm']").set('gravcomp', '1')
    hashes, joint_speeds, actuation = [], [], []
    rejection = None
    with TemporaryDirectory() as temp:
        paths = [Path(temp)/name for name in ('baseline.xml', 'body-gravcomp1.xml')]
        for tree,path in zip((original, modified), paths, strict=True):
            tree.write(path)
        with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')) as forbidden:
            models = [mj.MjModel.from_xml_path(str(path)) for path in paths]
            a,b = models
            body = a.body('upper_arm').id
            assert b.body('upper_arm').id == body
            assert a.body_gravcomp[body] == 0. and b.body_gravcomp[body] == 1.
            changed = np.flatnonzero(a.body_gravcomp != b.body_gravcomp).tolist()
            assert changed == [body]
            # Gravity compensation changes requested passive forces, not inertia
            # or geometry; ensure this probe did not accidentally edit either.
            for field in ('body_mass', 'body_ipos', 'body_iquat', 'body_inertia',
                          'dof_damping', 'dof_armature', 'geom_pos', 'geom_quat', 'geom_size'):
                np.testing.assert_array_equal(getattr(a,field), getattr(b,field))
            for index,path in enumerate(paths):
                try:
                    w, _, _, _ = load(path, assets, q)
                except ValueError as error:
                    assert index == 1, 'positive canonical control must be admitted'
                    rejection = str(error)
                    break
                if enable_ledger:
                    w.configure_impulse_ledger()
                w.control(q[:6])
                steps, drives = [], []
                speed = 0.
                for _ in range(2):
                    peak = w.step(1)
                    steps.append((state(w), peak))
                    speed = max(speed, float(np.linalg.norm(w.joint_velocities())))
                    if enable_ledger:
                        drives.append(w.impulse_ledger()['last_native_interval']['actuation'])
                hashes.append(digest(steps))
                joint_speeds.append(speed)
                actuation.append(drives)
            forbidden.assert_not_called()
    accepted = rejection is None
    if accepted:
        assert len(hashes) == 2
        same = hashes[0] == hashes[1]
        assert joint_speeds[0] > 0, 'a uniform zero-gravity-effect control would be inconclusive'
    else:
        same = None
    result = dict(kind='nondefault body gravity compensation admission characterization',
        native_sha256=actual, characterize=characterize, ledger_enabled=enable_ledger,
        changed_compiled_body_index=body, changed_compiled_body_name='upper_arm',
        compiled_default_gravcomp=0., compiled_requested_gravcomp=1.,
        compiled_inertia_geometry_damping_armature_unchanged=True,
        unsupported_request_accepted=accepted, admission_guard_passed=not accepted,
        rejection=rejection, native_public_two_tick_digests=hashes,
        native_same_as_noncompensated_control=same,
        native_joint_speed_norms_rad_s=joint_speeds,
        recorded_actuation_same=(actuation[0] == actuation[1]) if enable_ledger and accepted else None,
        recorded_actuation=actuation if enable_ledger else None,
        mujoco_dynamics_compared=False, mj_step_forbidden=True,
        foreign_snapshot_input=False, velocity_or_internal_state_injection=False,
        engine_settings_or_runtime_changed=False,
        interpretation='Acceptance of compiled nondefault gravcomp is a guard gap, not implemented/certified gravity compensation; no MuJoCo dynamics oracle was used')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'recorded_actuation'}))
    if accepted and not characterize:
        raise AssertionError('unsupported body gravcomp=1 accepted; reject until semantics are implemented')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--native-sha', required=True)
    parser.add_argument('--characterize', action='store_true')
    parser.add_argument('--enable-ledger', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.teacher_root, args.native_sha, args.output, args.characterize, args.enable_ledger)
