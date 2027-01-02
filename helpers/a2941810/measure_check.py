"""The path of a measurement without a play server: validate.py plays starts against a stand-in that answers with the states of plays measured before (so the plans change nothing), then the closing, the counts and evaluations.jsonl, all in a scratch folder.
For after a change of validate.py, rollouts.py or the counting, while a run uses the server. Some 5 GB of the GPU for a minute. usage: measure_check.py SCRATCH-FOLDER [WEIGHTS]"""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

if __name__ == '__main__':  # Not again in the render workers, which load this file too.
    OUT, WEIGHTS, REAL = Path(sys.argv[1]).resolve(), (sys.argv[2:] or ['grpo-1/weights-5'])[0], Path(os.environ['LEGO_PLANNER']) / 'other-commands'
    assert not OUT.exists() and 'App Storage' not in str(OUT), 'an empty place outside the data'
    FOLDER, SERVER, MOST_FRAMES = OUT / 'planner/other-commands/grpo2-measure-30', OUT / 'stand-in', 75
    (FOLDER / 'attempts').mkdir(parents=True)
    (SERVER / 'motion').mkdir(parents=True)
    old = [json.loads(line) for line in (REAL / 'grpo-measure-5b/attempts/attempts.jsonl').read_text().splitlines()]
    chosen = [next(r for r in old if r['command'] == command and r['test_kind'] == 'whole' and r['success'] == won) for command, won in (('grasp', True), ('place', False))]
    starts = [next(r for r in json.loads((REAL / 'grpo-measure-5b/STARTS.json').read_text()) if (r['name'], r['number']) == (c['start'], c['number'])) for c in chosen]
    (FOLDER / 'STARTS.json').write_text(json.dumps(starts))
    os.environ.update(COLLECT='1', WEIGHTS=WEIGHTS, STARTS=str(FOLDER / 'STARTS.json'), CODE=os.environ.get('CODE', os.environ['CODES'] + '/code-closing'), SLOTS='2', WORKERS='1', MOST='8', LIMIT='34', TOLD='{}', RECORDINGS=str(REAL / 'rl-starts-1/data'))
    import rollouts as r
    of = {c['start']: c for c in chosen}


class StandIn:
    def __init__(self, folder, memory):
        self.open, self.now, self.ready = {}, {}, []

    def hello(self):
        return dict(slots=2, mode='training', engine='stand-in')

    def empty(self, patience=0):
        pass

    def add(self, start, trajectory, late, limit_s=None):
        self.ready.append(dict(start=start, ready=True))

    def prepared(self):
        found, self.ready = self.ready, []
        return found

    def begin(self, slot, episode, start, keep_motion=False):
        play = of[start]
        z = np.load(REAL / 'grpo-measure-5b/attempts/motion' / f"{play['attempt']}.npz")
        self.now[slot] = dict(episode=episode, play=play, z={k: z[k] for k in z.files if k != 'info'}, frame=int(np.abs(z['time_s'] - play['outcome']['late_start']['time_s']).argmin()), last=None, begun=0)
        shutil.copyfile(REAL / 'grpo-measure-5b/attempts/motion' / f"{play['attempt']}.npz", SERVER / 'motion' / f'{episode}.npz')
        self.open[slot] = self.seen(slot)

    def seen(self, slot):
        own = self.now[slot]
        z, f = own['z'], own['frame']
        frames = np.clip(np.arange(f - 3, f + 1), 0, None)
        since = np.arange(own['last'] + 1 if own['last'] is not None else f, f + 1)
        applied = lambda which: z['applied_joint_targets_rad'][np.clip(np.round(z['time_s'][which] / .002).astype(int) - 1, 0, None)]
        own['last'], piece = f, own['play']['target']
        return dict(episode=own['episode'], start=own['play']['start']), dict(time_s=z['time_s'][frames], joints=z['joint_positions_rad'][frames], previous_applied=applied(frames), arm_poses=z['arm_poses_xyz_wxyz'][[f]], body_poses=z['body_poses_xyz_wxyz'][[f]],
                                                                            since_joints=z['joint_positions_rad'][since], since_applied=applied(since), since_arm=z['arm_poses_xyz_wxyz'][since], since_piece=z['body_poses_xyz_wxyz'][since, piece])

    def act(self, slot, episode, targets, then=None):
        own = self.now[slot]
        assert own['episode'] == episode and np.isfinite(targets).all() and targets.shape[1] == 6
        own['frame'], own['begun'] = own['frame'] + len(targets) - 1, own['begun'] + len(targets) - 1
        if own['begun'] < MOST_FRAMES and own['frame'] < len(own['z']['time_s']):
            self.open[slot] = self.seen(slot)
            return
        del self.now[slot]
        info, arrays = dict(ended=own['play']['outcome']), dict(final_time_s=own['z']['time_s'][[min(own['frame'], len(own['z']['time_s']) - 1)]])
        if then:
            self.begin(slot, *then)
            more, seen = self.open[slot]
            info.update(more)
            arrays.update(seen)
        self.open[slot] = info, arrays

    def answers(self):
        found, self.open = [(slot, *answer) for slot, answer in self.open.items()], {}
        return found


if __name__ == '__main__':
    import validate
    r.client_class = lambda: StandIn
    for leftover in ('server.json', 'starts.json', 'client.json'):
        (r.H / 'servers/stand-in' / leftover).unlink(missing_ok=True)
    validate.play_all(FOLDER / 'attempts', SERVER)
    rows = [json.loads(line) for line in (FOLDER / 'attempts/attempts.jsonl').read_text().splitlines()]
    assert len(rows) == 2 and {row['start']: row['success'] for row in rows} == {c['start']: c['success'] for c in chosen} and all(row['decisions'] >= 4 for row in rows)
    for row in rows:  # As play_round.sh closes a folder.
        assert all((FOLDER / 'attempts' / part / f"{row['attempt']}.npz").exists() for part in ('motion', 'decisions'))
        plans = np.load(FOLDER / 'attempts/decisions' / f"{row['attempt']}.npz")['plan_rad']
        print(row['start'], row['success'], row['decisions'], 'decisions, plans', plans.shape, 'finite', bool(np.isfinite(plans).all()))
    (FOLDER / 'attempts/CLOSED').write_text('2 attempts\n')
    shutil.rmtree(r.H / 'servers/stand-in')
    for name in ('1', '2', '3', '5', '5b'):
        (FOLDER.parent / f'grpo-measure-{name}').symlink_to(REAL / f'grpo-measure-{name}')
    (OUT / 'root/outputs/grpo-2').mkdir(parents=True)
    import subprocess
    print(subprocess.run([sys.executable, 'grpo_measure.py', 'grpo-measure-2', 'grpo2-measure-30'], env=dict(os.environ, LEGO_PLANNER=str(OUT / 'planner'), LEGO_ROOT=str(OUT / 'root')), capture_output=True, text=True, check=True).stdout)
    print((OUT / 'root/outputs/grpo-2/evaluations.jsonl').read_text().splitlines()[-1])
