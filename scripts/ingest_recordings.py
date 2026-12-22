"""Import finished recorder packets as canonical trajectories, then refresh the SFT view.

usage: ingest_recordings.py DATA PACKET_DIR [PACKET_DIR ...]

This is the only code that understands the recorder's own files. A packet needs
``manifest.json`` and ``episode.npz``. A recording whose pile is not published,
or whose arrays disagree with each other, is reported and not imported. Missing
applied controls or outcome evidence do not block import; the SFT view lists
such recordings with the reason it leaves them out.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from so101.pile_state import find_pile
from so101.sft_view import SftView, add_new, current, publish
from so101.trajectory_data import save_trajectory


def optional(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def confirmed(folder, manifest, checksum):
    """Outcome from evidence bound to this recording; a planned success is not one."""
    surface, signed = optional(folder / 'surface_task_outcome.json'), optional(folder / 'signed_rest_behavior.json')
    if surface.get('recording_sha256') == checksum and isinstance(surface.get('task_outcome'), bool):
        return surface['task_outcome']
    if signed.get('source_sha256') == checksum and signed.get('behavior_success') is True:
        return True
    for value in (optional(folder / 'behavior.json').get('behavior_success'), manifest.get('original_behavior_pass')):
        if isinstance(value, bool):
            return value
    return None


def control_streams(folder, ticks, controls):
    """Measured joints and physically applied controls, cross-checked when recorded twice."""
    result = {}

    def put(name, value):
        if name in result and not np.array_equal(result[name], value):
            raise ValueError(f'recorded {name} streams differ')
        result[name] = value

    def clock(value):
        if not np.array_equal(value, np.arange(controls + 1) - 1):
            raise ValueError('applied controls are not indexed by the previous tick')

    for path in (folder / 'native_causal.npz', folder / 'public/native_causal.npz'):
        if path.is_file():
            stream = arrays(path)
            clock(stream['previous_control_index'])
            valid = stream['has_previous_applied'].reshape(-1)
            if not np.array_equal(stream['obs_to_tick'], ticks) or valid[0] or not valid[1:].all():
                raise ValueError('causal stream clock differs')
            put('applied_joint_targets_rad', stream['previous_applied_joint_setpoints_rad'][1:])
            if 'joint_q_rad' in stream:
                put('tick_joint_positions_rad', stream['joint_q_rad'])
    if (folder / 'episode.applied.npz').is_file():
        stream = arrays(folder / 'episode.applied.npz')
        clock(stream['previous_applied_control_index'])
        put('applied_joint_targets_rad', stream['applied_joint_setpoints_rad'])
    if (folder / 'episode.proprio.npz').is_file():
        stream = arrays(folder / 'episode.proprio.npz')
        clock(stream['previous_control_index'])
        put('tick_joint_positions_rad', stream['joint_q_rad'])
        if 'joint_qdot_rad_s' in stream:
            put('tick_joint_velocities_rad_s', stream['joint_qdot_rad_s'])
    before, final = folder / 'pre_action_joints.npz', folder / 'terminal_measured_state.npz'
    if before.is_file() and final.is_file():
        first, last = arrays(before), arrays(final)
        if int(last['completed_tick']) != controls:
            raise ValueError('terminal state tick differs')
        put('tick_joint_positions_rad', np.concatenate([first['q_rad'], last['q_rad'].reshape(1, 6)]))
        put('applied_joint_targets_rad', first['servo_setpoint_after_ff_rad'])
    return result


def ingest(data, folder):
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    checksum = hashlib.sha256((folder / 'episode.npz').read_bytes()).hexdigest()
    if manifest.get('recording_sha256') != checksum:
        raise ValueError('recording hash differs from its manifest')
    pile = find_pile(data / 'piles', manifest['pile_sha256'])
    raw = arrays(folder / 'episode.npz')
    if [text.encode() for text in json.loads(raw.pop('texts').item())] != list(pile.part_bytes):
        raise ValueError('recorded parts differ from the pile catalog')
    time, requested = raw.pop('t'), raw.pop('cmd')
    rates = [dt for dt in (.002, .001, .0005) if 0 <= len(requested) - round(time[-1] / dt) < 1 / 30 / dt + 1]
    if len(rates) != 1:
        raise ValueError('cannot determine the control interval')
    target, goal, phrase = int(raw.pop('target')), raw.pop('goal'), manifest['command']
    xy = [float(v) for v in goal.reshape(-1)[:2]] if phrase in ('place', 'push') else None
    frozen = optional(folder / 'frozen_command_source.json')
    if frozen:
        given = frozen.get('goal_xy')
        given = [float(v) for v in (given.split(',') if isinstance(given, str) else given)][:2] if given is not None else None
        if ((frozen['command'], frozen['target_index'], frozen['source_tick'], frozen['target_part']) != (phrase, target, 0, pile.part_ids[target])
                or (xy is not None and given is not None and not np.allclose(given, xy, rtol=0, atol=1e-7))):
            raise ValueError('declared command differs from the recording')
        xy = given if xy is not None and given is not None else xy
    channels = dict(
        time_s=time, phase=raw.pop('phase'), joint_positions_rad=raw.pop('q'), arm_poses_xyz_wxyz=raw.pop('links'),
        body_poses_xyz_wxyz=raw.pop('bodies'), requested_joint_targets_rad=requested, tick_phase=raw.pop('tick_phase'), recorder_goal=goal,
        **control_streams(folder, np.rint(time / rates[0]).astype(np.int64), len(requested)))
    static_boxes = json.loads(raw.pop('rim').item())
    channels.update({'recorder_' + name: value for name, value in raw.items()})
    result = manifest.get('result') if isinstance(manifest.get('result'), dict) else {}
    return save_trajectory(data / 'trajectories', dict(
        trajectory_id='traj_' + checksum[:20], recording_id=manifest.get('id', folder.name), recording_sha256=checksum, source=str(folder),
        pile_id=pile.path.parent.name, pile_sha256=pile.sha256, robot_sha256=manifest['robot_sha256'], seed=manifest['seed'],
        command=dict(phrase=phrase, target_index=target, goal_xy=xy), target_boxes=None, static_boxes=static_boxes, control_dt_s=rates[0],
        success=confirmed(folder, manifest, checksum),
        sft_exclusion=('withheld by its source' if manifest.get('training_admission') is False
                       else 'private prefix, not a standalone command' if manifest.get('standalone') is False
                       else 'independent evaluation family' if manifest.get('split') in ('held', 'validation', 'heldout', 'test') else None),
        prefix_ticks=manifest.get('prefix_ticks') or result.get('source_prefix_ticks'),
        prefix_sha256=manifest.get('prefix_sha256') or result.get('source_prefix_sha256')), channels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('packets', type=Path, nargs='*')
    args = parser.parse_args()
    failed = {}
    for folder in args.packets:
        try:
            print('imported', ingest(args.data, folder), flush=True)
        except (ValueError, KeyError, FileNotFoundError) as error:
            failed[str(folder)] = f'{type(error).__name__}: {error}'
    store = args.data / 'sft'
    report = SftView(store / 'revisions' / current(store)).report
    before = len(report['recordings'])
    skipped = add_new(report, args.data / 'trajectories')
    del report['successful_episodes']
    if len(report['recordings']) > before:
        publish(store, report)
    print(json.dumps(dict(failed=failed, added=len(report['recordings']) - before, not_in_sft=skipped, revision=current(store)), indent=1))
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
