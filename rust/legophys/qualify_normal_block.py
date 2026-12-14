"""Fresh commanded-task qualification for the intentional normal-block checkpoint.

Never restores old snapshots or asserts cross-version noninterference. Replays
unchanged recorded commands; observer-off/on must remain exactly identical in
THIS native. Recomputes the existing teacher grader, preserving its unresolved
force/full-lift failure. Actual four-command partial tapes are coverage only.
"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import __version__
from legophys.mjcf_scene import load
from so101 import rust_demonstrations as demo
from check_api import state
from impulse_ledger_checks import physical, balance, digest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(root, assets, initial, frames, output, episode=None):
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    off, _, _, _ = load(root/'model.xml', assets, q)
    on, _, _, _ = load(root/'model.xml', assets, q)
    reconstructed = physical(off)
    assert reconstructed == physical(on)
    # The compiler normalizes input quaternions. Record binary64 roundoff in
    # portable qpos reconstruction instead of calling it bit-exact old state.
    initial_errors = {key:float(np.max(np.abs(np.asarray(reconstructed[key])-np.asarray(initial[key]))))
                      for key in reconstructed}
    assert all(value <= 32*np.finfo(float).eps for value in initial_errors.values()), initial_errors
    assert initial['tick'] == 0
    on.configure_impulse_ledger(True)
    props = off.body_mass_properties()
    hashes, rows = [], []
    linear = angular = 0.
    exact_recorded = 0
    first_changed = None
    max_overlap = max_static = 0.
    for frame in frames:
        pre = physical(off)
        off.control(frame['action']['joint_targets_rad'])
        on.control(frame['action']['joint_targets_rad'])
        evidence = []
        frame_overlap = frame_static = 0.
        for _ in range(frame['action']['ticks']):
            before = physical(off)
            peak = off.step(1)
            assert on.step(1) == peak
            assert state(off) == state(on)
            after = physical(on)
            ledger = on.impulse_ledger()['last_native_interval']
            assert ledger['body_velocity_impulses_complete']
            assert ledger['dropped_records'] == ledger['arm_metadata_misses'] == 0
            assert not ledger['full_arm_momentum_complete'] and not ledger['hardware_validated']
            for body, prop in enumerate(props, 1):
                residual = balance(before, after, prop, body, on.dt, ledger)
                lin = float(np.linalg.norm(residual['linear_unexplained_ns']))
                ang = float(np.linalg.norm(residual['frozen_inertia_angular_unexplained_nms']))
                linear, angular = max(linear,lin), max(angular,ang)
                assert lin < 1e-12 and ang < 1e-14
            diag = demo.diagnostics(off,1)
            frame_overlap = max(frame_overlap,diag['max_overlap_m'])
            frame_static = max(frame_static,diag['max_static_overlap_m'])
            p, arm = off.poses()[0], off.arm_poses()[4]
            evidence.append(dict(tick=off.tick,target_body_id=1,
                relative_position_m=demo.relative_position(p,arm),
                relative_quaternion_wxyz=demo.relative_quaternion(p,arm),
                jaw_loads_n=diag['jaw_loads_n'],target_z_m=p[2],
                max_overlap_m=diag['max_overlap_m'],max_static_overlap_m=diag['max_static_overlap_m']))
            hashes.append(digest((after,off.contacts(),off.arm_contacts(),off.self_contacts(),
                                  off.jaw_loads(1),off.jaw_balance(),peak)))
        post = physical(off)
        exact = post == frame['post']
        exact_recorded += exact
        if not exact and first_changed is None:
            first_changed = off.tick
        diag.update(all_native_ticks_checked=True,substep_max_overlap_m=frame_overlap,
                    substep_max_static_overlap_m=frame_static,tick_evidence=evidence)
        max_overlap, max_static = max(max_overlap,frame_overlap), max(max_static,frame_static)
        rows.append(dict(pre=pre,post=post,action=frame['action'],diagnostics=diag,dt_s=off.dt,
                         phase=frame.get('phase'),decision_id=frame.get('decision_id')))
    snapshot = off.save()
    if __version__ == '0.6.0':
        assert snapshot.startswith(b'LEGOPHYS\x00\x06')
    clone = type(off).restore(snapshot) # Exact current native only.
    assert clone.step(10) == off.step(10) and state(clone) == state(off)
    # A framing rejection is tested without passing any foreign snapshot bytes.
    if __version__ == '0.6.0':
        for old in (4,5):
            try:
                type(off).restore(b'LEGOPHYS\x00'+bytes([old])+snapshot[10:])
            except ValueError:
                pass
            else:
                raise AssertionError('older snapshot frame accepted')
    report = dict(package_version=__version__,native_sha256=sha(native.__file__),
        source_root=str(root),source_model_sha256=sha(root/'model.xml'),
        original_recorded_frames_digest=digest(frames),
        ticks=len(hashes),frames=len(rows),initial_reconstruction_field_errors=initial_errors,
        per_tick_digest=digest(hashes),
        per_tick_digests=hashes,observer_off_on_exact_ticks=len(hashes),
        exact_original_recorded_post_states=exact_recorded,first_changed_original_post_tick=first_changed,
        terminal_state=rows[-1]['post'],max_overlap_m=max_overlap,max_static_overlap_m=max_static,
        max_linear_balance_residual_ns=linear,max_frozen_inertia_balance_residual_nms=angular,
        full_arm_static_angular_hardware_force_validation=False,
        same_exact_native_continuation_ticks=10,foreign_snapshot_input=False,mj_step_forbidden=True,
        dynamics_change_expected=True,completion_claim=False)
    if episode is not None:
        report['existing_unmodified_teacher_grade'] = demo.grade_episode(episode,rows)
        report['grader_source_sha256'] = sha(demo.__file__)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('per_tick_digests','terminal_state')}),flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher-root',type=Path,required=True)
    p.add_argument('--actual-root',type=Path,required=True)
    p.add_argument('--actual-decisions',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert __version__ in ('0.5.0','0.6.0')
    a.output.mkdir(parents=True,exist_ok=False)
    teacher=json.loads((a.teacher_root/'episode-teacher.json').read_text())
    actual=json.loads((a.actual_root/'scene.json').read_text())
    inputs={}
    for root,xml_sha,assets in ((a.teacher_root,teacher['scene']['xml_sha256'],teacher['scene']['assets']),
                               (a.actual_root,actual['scene_xml_sha256'],actual['scene_assets'])):
        assert sha(root/'model.xml') == xml_sha
        inputs[str(root/'model.xml')]=xml_sha
        for asset in assets:
            assert sha(asset['path']) == asset['sha256']
            inputs[asset['path']]=asset['sha256']
    frames_path=a.teacher_root/'full-actual-frames.jsonl'
    inputs[str(frames_path)]=sha(frames_path)
    teacher_frames=[json.loads(line) for line in frames_path.read_text().splitlines()]
    actual_frames=[]
    for decision in range(1,a.actual_decisions+1):
        path=a.actual_root/f'decision-{decision:03d}'/'frames.jsonl'
        inputs[str(path)]=sha(path)
        actual_frames.extend(json.loads(line) for line in path.read_text().splitlines())
    with patch.object(mj,'mj_step',side_effect=AssertionError('MuJoCo dynamics forbidden')):
        t=replay(a.teacher_root,Path(teacher['scene']['assets'][0]['path']).parent,
                 teacher['initial_state'],teacher_frames,a.output/'teacher.json',teacher)
        d=replay(a.actual_root,Path(actual['scene_assets'][0]['path']).parent,
                 actual['initial_state'],actual_frames,a.output/'actual-partial.json')
    (a.output/'inputs.json').write_text(json.dumps(dict(inputs=inputs,
        native_sha256=sha(native.__file__),teacher_ticks=t['ticks'],actual_ticks=d['ticks'],
        actual_decisions=a.actual_decisions,partial_tape_not_complete_four_command_qualification=True),indent=2)+'\n')


if __name__ == '__main__':
    main()
