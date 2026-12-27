"""Test: corrections from the player's kept states against corrections by replay, bit for bit. usage: states_against_replay.py prepare FOLDER | compare FOLDER

prepare   FOLDER/attempts with the server's own sample (results/server-states/sample, its plans taken from the orders it carried out) and two old grasps that touch the piece, whose states are kept here while they are repeated
compare   FOLDER/with and FOLDER/without, two outputs of own_attempts.py run: every motion.npz must be the same
"""
import json
from pathlib import Path
import shutil
import sys

import continue_commands as driver
import numpy as np

from collect_trajectories import ROBOT
from planner_takeover import PATIENT_S, advance, at_frames
from so101 import arm_planner as planner
from so101 import demo_recorder, moments
from so101.episodes import PreparedStart
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
DATA, OLD = E / 'other-commands/new-starts/data', ('d503a', 'd504a')


def prepare(folder):
    out = folder / 'attempts'
    for name in ('motion', 'decisions', 'states'):
        (out / name).mkdir(parents=True, exist_ok=True)
    lines, sample = [], E / 'results/server-states/sample'
    shutil.copy(sample / 'e1-0-1.npz', out / 'motion/e1-0-1.npz')
    shutil.copy(sample / 'e1-0-1.states', out / 'states/e1-0-1.states')
    with np.load(sample / 'e1-0-1.npz') as file:
        info, told = json.loads(str(file['info'])), file['requested_joint_targets_rad']
    ticks = moments.ticks(sample / 'e1-0-1.states')
    np.savez(out / 'decisions/e1-0-1.npz', time_s=np.array(ticks) * driver.DT, plan_rad=np.array([at_frames(told, tick, 50) for tick in ticks]))
    trajectory = 'pile_1775/traj_784a9ec5d6d9f61c2566'
    target = json.loads((E / 'data/trajectories' / trajectory / 'trajectory.json').read_text())['command']['target_index']
    lines.append(dict(attempt='e1-0-1', command='grasp', success=False, trajectory=trajectory, target=target, late=dict(phase='approach', offset_s=.034, occurrence=0), kind='whole', weights=dict(name='sample'), motion=True, outcome=info))
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
    demo_recorder.engine(wheels=DATA / 'engine')
    arm, old = planner.Arm(str(DATA / 'robot' / ROBOT)), {row['attempt']: row for row in map(json.loads, (E / 'attempts-21/attempts.jsonl').read_text().splitlines())}
    for name in OLD:
        for kind in ('motion', 'decisions'):
            shutil.copy(E / 'attempts-21' / kind / f'{name}.npz', out / kind / f'{name}.npz')
        line, build = old[name], dict(native_sha256=driver.ENGINE_SHA256, settings=driver.ENGINE_SETTINGS)
        recording = load_trajectory(DATA / 'trajectories' / line['trajectory'])
        start, trial = PreparedStart(arm, recording, line['late'], build=build), driver.PolicyTrial(arm, recording, None, line['late'], build)
        with np.load(out / 'motion' / f'{name}.npz') as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        with np.load(out / 'decisions' / f'{name}.npz') as file:
            ticks = [round(float(t) / driver.DT) for t in file['time_s']]
        kept = moments.Moments(arm, start)
        for tick in ticks:
            assert advance(trial, motion, tick) == 0
            kept.keep(trial)
        kept.write(out / 'states' / f'{name}.states')
        print(name, len(kept.kept), 'states', kept.error)
        lines.append(line)
    (out / 'attempts.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))


def compare(folder):
    def rows(name):
        found = {}
        for path in (folder / name / 'states').glob('*.json'):
            result = json.loads(path.read_text())
            print(name, path.stem, round(result['seconds']), 's', result.get('error'), result['left_moments'], result['spent'])
            for state in result['states']:
                for row in state['rows']:
                    found[state['id']] = row, state['made'], state['miss']
        return found
    a, b, same = rows('with'), rows('without'), True
    same &= a.keys() == b.keys() and len(a) > 0
    for key in a:
        (x, made, note), (y, _, other) = a[key], b[key]
        alike = note == other and [t['why'] for t in x['tries']] == [t['why'] for t in y['tries']] and bool(x.get('saved')) == bool(y.get('saved'))
        if alike and x.get('saved'):
            with np.load(x['saved'] + '/motion.npz') as p, np.load(y['saved'] + '/motion.npz') as q:
                alike = set(p.files) == set(q.files) and all(np.array_equal(p[n], q[n]) for n in p.files)
        print(key, made, x['kind'], bool(x.get('saved')), 'IDENTICAL' if alike else 'DIFFERENT')
        same &= alike
    print('ALL IDENTICAL' if same else 'NOT IDENTICAL', len(a))


if __name__ == '__main__':
    dict(prepare=prepare, compare=compare)[sys.argv[1]](Path(sys.argv[2]))
