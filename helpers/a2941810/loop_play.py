"""The plays of the continuous loop: between two stretches of lessons the running mean plays fresh tasks, each only once, with the weights as they are in memory. Training piles, never a score.
Tasks: planner/loop/tasks/*.json, form of loop-4's STARTS.json. Every finished play goes to planner/loop/plays (see FORMAT.txt); one line a round to OUT/plays.jsonl, the running learning curve."""
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import rollouts as r
from play_groups import group_of
from loop_publish import ask_only, barred
from rl_sft import Timed
from so101.control_model.seen_command import Errors
from so101.rollout_policy import ROWS, Episode, Known, Renders, play_steps
from so101.trajectory_data import decode_actions, decode_joints, encode_joints, load_trajectory

L = Path(os.environ['LEGO_PLANNER']) / 'loop'
number = lambda name, usual: type(usual)(os.environ.get(name, usual))


def told(row, recordings, folder=L):
    """The row, with a recording that really gives its order. Server and renderer read the order from trajectory.json; a fresh task tells an old recording's scene another piece or goal, so it gets an own one, marked as a start only and never taught (as make_standard.py)."""
    old = recordings / 'trajectories' / row['trajectory']
    doc = json.loads((old / 'trajectory.json').read_text())
    have, target, goal = doc['command'], row.get('target', doc['command']['target_index']), row.get('goal') if row['command'] in ('place', 'push') else None
    if have['phrase'] == row['command'] and have['target_index'] == target and (goal is None or np.abs(np.subtract(load_trajectory(old).command['goal_xy'], goal)).max() < .001):
        return row
    if row['command'] not in ('place', 'grasp') or row['command'] == 'place' and goal is None:
        raise ValueError('only places and grasps can be told anew')
    command = dict(phrase=row['command'], target_index=target, **({} if goal is None else dict(goal_xy=[float(v) for v in goal], goal_point='resting box centre')))
    sha = hashlib.sha256(f"{doc['recording_sha256']}:loop:{json.dumps(command, sort_keys=True)}".encode()).hexdigest()
    doc.update(command=command, recording_sha256=sha, trajectory_id=f'traj_{sha[:20]}', recording_id=f"{doc['pile_id']}-{row['command']}-{target}-{sha[:8]}", correction=dict(use='start only, never taught; the scene of a recording with another order'))
    own = folder / 'told/data/trajectories' / doc['pile_id'] / doc['trajectory_id']
    own.mkdir(parents=True, exist_ok=True)
    if not (own / 'motion.npz').exists():
        os.link((old / 'motion.npz').resolve(), own / 'motion.npz')
    (own / 'trajectory.json').write_text(json.dumps(doc))
    link = recordings / 'trajectories' / doc['pile_id'] / doc['trajectory_id']
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        link.symlink_to(os.path.relpath(own, link.parent))  # Relative: the server sees the folder under another name.
    return dict(row, trajectory=f"{doc['pile_id']}/{doc['trajectory_id']}", base=row['trajectory'], recording_id=doc['recording_id'], target=target)


def kind_of(row):
    """What is counted together: the commands, and two kinds of places far out as on Matt's page (05e6eddd, far-NNN.json) apart: see play_groups.py."""
    return group_of(row)


class Playing(Timed):
    def targets(self, chunk, previous_applied, limits):
        """What is sent, as a view of the whole plan, which is saved with the play."""
        last = encode_joints(previous_applied, limits).astype(np.float32)
        return decode_joints(decode_actions(chunk, last, self.normalization), limits)[:ROWS]


class Plays:
    def __init__(self, loaded, learns, mean, out, server, engine_sha256, say, folder=L):
        self.loaded, self.learns, self.mean, self.log, self.server, self.say, self.folder = loaded, learns, mean, out / 'plays.jsonl', server, say, folder
        self.engine, self.renders, self.policy = engine_sha256, None, Playing(loaded, sizes=(4, 8, 16))
        self.many = {command: int(count) for command, count in (word.split('=') for word in os.environ.get('LOOP_TASKS', 'place=45,grasp=10,push=5').split(','))}
        self.recordings, self.never = Path(os.environ['RECORDINGS']), barred()
        place = r.H / 'servers' / server.name
        place.mkdir(parents=True, exist_ok=True)
        hello, self.asked_file = place / 'server.json', place / 'starts.json'
        self.client = r.client_class()(server, place / 'client.json')
        known = json.loads(hello.read_text()) if hello.exists() else {}
        if known.get('server') == str(server):
            self.info = known['info']
        else:
            self.info = self.client.hello()
            hello.write_text(json.dumps(dict(server=str(server), info=self.info)))
        assert self.info['mode'] == 'training', 'never learn from plays of an evaluation server'
        self.client.empty()
        self.asked = json.loads(self.asked_file.read_text()) if self.asked_file.exists() else {}
        (folder / 'plays').mkdir(parents=True, exist_ok=True)
        lines = folder / 'plays/attempts.jsonl'
        self.played = {json.loads(line)['start'] for line in lines.read_text().splitlines()} if lines.exists() else set()
        self.round = max((json.loads(line)['round'] for line in lines.read_text().splitlines()), default=0) if lines.exists() else 0
        self.rows, self.errors, self.read, self.refused = {}, Counter(), {}, Counter()
        self.tend()

    def tend(self):
        """Between two steps: new lists, answers of the server, and enough starts prepared for the next round. Takes no time worth mentioning."""
        for file in sorted((self.folder / 'tasks').glob('*.json')):
            stamp = file.stat().st_mtime
            if self.read.get(file.name) == stamp:
                continue
            try:
                rows = json.loads(file.read_text())
            except ValueError:  # Still being written.
                continue
            self.read[file.name] = stamp
            for row in rows:
                pile, skip, hopeless = row['trajectory'].split('/')[0], Path(__file__).with_name('loop-skip.txt'), self.folder / 'tasks/no-grasp-at-start.jsonl'
                if not row.get('proven') and hopeless.exists() and (row['trajectory'], row.get('target')) in {(own['trajectory'], own['target']) for own in map(json.loads, filter(str.strip, hopeless.read_text().splitlines()))}:
                    self.refused['no grasp fits at the start'] += 1  # 21f1f7ff, Dec 31: such a play can only fail and gives no lesson.
                    continue
                why = 'its piece is taught already' if skip.exists() and row['name'] in skip.read_text().split() else 'not for training' if row.get('use') != 'training' else 'barred pile' if pile in self.never else 'ask-only pile' if ask_only(pile) else 'no recording' if not (self.recordings / 'trajectories' / row['trajectory'] / 'trajectory.json').exists() else ''
                if why:
                    self.refused[why] += 1
                elif row['name'] not in self.played and row['name'] not in self.rows:
                    try:
                        self.rows[row['name']] = told(row, self.recordings, L)
                    except (ValueError, KeyError, OSError) as error:
                        self.refused[repr(error)[:80]] += 1
        changed = False
        for answer in self.client.prepared():
            changed, self.asked[answer['start']] = True, 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
        for command, count in self.many.items():
            own = [name for name, row in self.rows.items() if kind_of(row) == command and not self.asked.get(name, '').startswith('refused')]
            waiting = [name for name in own if self.asked.get(name) in ('ready', 'asked')]
            for name in [name for name in own if name not in self.asked][:max(0, self.waiting_wanted(command, count) - len(waiting))]:
                row = self.rows[name]
                self.client.add(name, row['trajectory'], row['late'], row.get('limit_s'))
                changed, self.asked[name] = True, 'asked'
        if changed:
            self.asked_file.write_text(json.dumps(self.asked))

    def waiting_wanted(self, command, count):
        return count * 3 // 2 + 1

    def ready(self):
        """The names to play now, in the shares asked for; the oldest tasks first. Usual places stand in for far ones that are missing."""
        found = {command: [name for name, row in self.rows.items() if kind_of(row) == command and self.asked.get(name) == 'ready'] for command in self.many}
        missing = max(0, self.many.get('far', 0) - len(found.get('far', [])))
        return {command: own[:self.many[command] + (missing if command == 'place' else 0)] for command, own in found.items()}

    def forget(self, name):
        if self.asked.pop(name, None) == 'ready':
            self.client.drop(name)  # Its memory on the server.
        self.rows.pop(name, None)
        self.asked_file.write_text(json.dumps(self.asked))

    def play(self, step):
        self.tend()
        began, chosen = time.time(), [name for own in self.ready().values() for name in own]
        if len(chosen) < number('LOOP_LEAST', 20):
            self.say('NO PLAYS: only', len(chosen), 'starts are ready', dict(Counter(self.asked.values()).most_common(3)), 'refused tasks', dict(self.refused))
            return None
        self.round += 1
        torch.mps.empty_cache()
        policy, config, normalization = self.loaded
        learned = {key: p.detach().clone() for key, p in self.learns.items()}
        episodes, saved, clock, before = [], set(), None, r.gpu_seconds()
        try:
            with torch.no_grad():
                for key, p in self.learns.items():
                    p.copy_(self.mean[key])
            self.renders = Renders(number('LOOP_RENDERERS', 3), config, normalization, kept=4, errors=Errors())
            known = {}
            for name in chosen:
                t = load_trajectory(self.recordings / 'trajectories' / self.rows[name]['trajectory'])
                known[name] = Known(t.folder, t.joint_limits)
            chosen.sort(key=lambda name: -self.rows[name]['pieces'])  # Physics takes longest in large piles.
            episodes = [Episode(f'r{self.round:04}-{k:02}-{int(began)}', name, seed=self.rows[name].get('seed', 0) + 7, keep_motion=True) for k, name in enumerate(chosen)]
            steps = play_steps(episodes, known, [(self.client, dict(self.info, slots=min(self.info['slots'], number('LOOP_SLOTS', 48))))], self.policy, self.renders, 0., keep=True, most=16, silence=300., most_busy=150., most_withdrawn=4)
            weights = dict(name=self.name or f'{self.log.parent.name}, mean after step {step}', told={})
            while clock is None:
                policy.model.picture_features = None
                try:
                    next(steps)
                except StopIteration as end:
                    clock = end.value
                for episode in episodes:
                    if episode.outcome is not None and episode.name not in saved:
                        saved.add(episode.name)
                        self.keep(episode, weights, step)
        finally:
            if self.renders:
                self.renders.close()
                self.renders = None
            policy.model.picture_features = None
            with torch.no_grad():
                for key, p in self.learns.items():
                    p.copy_(learned[key])
            learned = None
            if clock is None:  # Broken off: the server's slots must be free for the next round.
                self.client.empty()
            gc.collect()
            torch.mps.empty_cache()
        gone, spent = time.time() - began, r.gpu_seconds()
        by = {command: [e for e in episodes if e.start in self.played_rows and kind_of(self.played_rows[e.start]) == command and e.success is not None] for command in self.many}
        row = dict(round=self.round, step=step, at=time.strftime('%FT%TZ', time.gmtime()), took_s=round(gone, 1), plays=sum(map(len, by.values())), errors=sum(e.success is None for e in episodes),
                   success={command: [sum(bool(e.success) for e in own), len(own)] for command, own in by.items() if own}, playing_s=round(clock['wall_s'], 1), deciding_s=round(clock['decide'], 1), decisions=clock['decisions'], batches=clock['batches'], waiting_s=round(clock['render_wait'], 1),
                   gpu_share=round((spent.get(os.getpid(), 0) - before.get(os.getpid(), 0)) / gone, 2))
        if self.looking and self.looking.poll() is None:
            self.looking.wait(120)
        self.looking = subprocess.Popen(['nice', '-n', '5', sys.executable, '-W', 'ignore', str(Path(__file__).parent / 'loop_look.py'), str(self.folder / 'plays'), str(self.log), json.dumps(row)])  # Adds first hold and empty closings and writes the line.
        self.say('PLAYED', json.dumps(row))
        return row

    played_rows, looking, name = {}, None, None

    def keep(self, episode, weights, step):
        row = self.rows.get(episode.start) or self.played_rows[episode.start]
        self.played_rows[episode.start] = row
        if episode.success is None:
            self.errors[episode.start] += 1
            self.say(episode.name, 'error:', str((episode.outcome or {}).get('error'))[:150])
            if self.errors[episode.start] >= 2:
                self.forget(episode.start)
            return
        extra = {key: value for key, value in row.items() if key not in ('name', 'number', 'seed')}
        r.save(self.folder / 'plays', episode, dict(extra, start=episode.start, number=0, repeat=0, pile=row['trajectory'].split('/')[0], for_score=False, engine_sha256=self.engine, round=self.round, step=step, played_at=int(time.time())), self.server, weights)
        self.played.add(episode.start)
        self.forget(episode.start)
