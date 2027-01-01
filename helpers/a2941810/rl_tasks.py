"""Which tasks an RL cycle plays, and from how far back (for rl_sft.py). New tasks first; the distance is kept per group of tasks (command x size of the pile), since a single task comes back only after dozens of cycles.
A group that succeeds in more than FAR of its tries at its distance starts further back, one below NEAR closer. Around it a spread, and always some from where the recording begins."""
from collections import Counter
import os

import numpy as np

HALF_REST = os.environ.get('HALF_REST') == '1'

LADDER = {0: 1.5, 1: 'as listed', 2: 4., 3: 6., 4: 'rest'}  # Seconds before the phase that counts (the jaws close, the push, the setting down); as listed: 2 to 3.5 s.
FAR, NEAR, ENOUGH = .8, .35, 24  # Tries of a group at its distance before it may move.
SPREAD = {'rest': .15, 'earlier': .2, 'later': .1}
GRASPS_FROM_REST = .4  # At least a third of the grasps begin where the arm rests: whole grasps fell from 18 to 10 of 22 while nearly all began close by (Dec 29).


def moment_of(row):
    """Seconds after the start of the row's phase at which what counts happens. Zero where the phase itself is that; some pushes and places are listed from an earlier phase, with ``before_s``."""
    return row['late']['offset_s'] + row['before_s'] if 'before_s' in row else 0.


def length(trajectory, row):
    """Seconds from where the recording sets out to what counts."""
    from so101.policy_trial import start_tick

    first = next(str(phase) for phase in trajectory['tick_phase'] if phase != 'settle')
    return round((start_tick(trajectory, **dict(row['late'], offset_s=0.)) - start_tick(trajectory, first, .034)) * .002 + moment_of(row), 3)


def group_of(row):
    return f"{'finish push' if row.get('part') == 'finish' else 'grasp and place' if row['command'] == 'place' and row['late']['phase'] == 'close' else row['command']} {'80+' if row['pieces'] >= 80 else '40-79' if row['pieces'] >= 40 else 'under 40'}"


class Tasks:
    def __init__(self, load, ask, state=None, ahead=48):
        """``load(row)``: the row's recording. ``ask(row)``: has the server prepare it."""
        state = state or {}
        self.load, self.ask, self.ahead = load, ask, ahead
        self.used, self.level, self.tries = Counter(state.get('used', {})), dict(state.get('level', {})), {k: list(v) for k, v in state.get('tries', {}).items()}
        self.base, self.rows, self.planned, self.refused, self.at = {}, {}, [], set(), {}

    def now(self, group):
        return self.level.get(group, 0 if group.startswith('push') else 1)  # Pushes: 8 of 48 from the listed distance (cycle 4).

    def state(self):
        return dict(used=dict(self.used), level=self.level, tries=self.tries)

    def add(self, row):
        self.base[row['name']] = row

    def variant(self, name, step):
        from so101.policy_trial import start_tick

        row = self.base[name]
        if step == 1:
            return dict(row, base=name, before_s=round(moment_of(row) - row['late']['offset_s'], 3))
        trajectory = self.load(row)
        late = dict(phase=next(str(phase) for phase in trajectory['tick_phase'] if phase != 'settle'), offset_s=.034, occurrence=0) if step == 4 else dict(row['late'], offset_s=round(moment_of(row) - LADDER[step], 3))
        try:
            tick, listed = start_tick(trajectory, **late), start_tick(trajectory, **row['late'])
        except ValueError:
            return None
        return None if step > 1 and tick >= listed or step < 1 and tick <= listed else dict(row, name=f"{name}_{'rest' if step == 4 else str(LADDER[step]).replace('.', '-') + 's'}", base=name, late=late, before_s=LADDER[step] if step < 4 else length(trajectory, row))

    def plan(self, rng):
        """Keeps enough tasks in preparation: those played least, in the order of the list, each from its group's distance or near it."""
        busy = {self.rows[name]['base'] for name in self.planned}
        free = [name for name in self.base if name not in busy]
        order = sorted(range(len(free)), key=lambda i: self.used[free[i]])
        for i in order:
            if len(self.planned) >= self.ahead:
                break
            name, chance = free[i], rng.random()
            now = self.now(group_of(self.base[name]))
            if self.base[name].get('part') == 'finish':  # Listed in the middle of the push: only from there.
                now, chance = 1, 1.
            whole = self.base[name]['command'] == 'grasp' and rng.random() < (GRASPS_FROM_REST - SPREAD['rest']) / (1 - SPREAD['rest'])
            step = 4 if whole or chance < SPREAD['rest'] else min(4, now + 1) if chance < SPREAD['rest'] + SPREAD['earlier'] else max(0, now - 1) if chance < sum(SPREAD.values()) else now
            if HALF_REST:  # The RL test (rl-plan.md): half from rest, half as listed or 1.5 s before; no distances that move.
                step = 4 if chance < float(os.environ.get('REST_SHARE', .5)) else 1 if chance < .8 else 0  # REST_SHARE: .7 from the end of the test on.
            if os.environ.get('LISTED') == '1':  # GRPO (Jan 1): the list is mixed already; every line as it stands, in its order.
                if name not in self.refused:
                    self.rows[name], self.at[name] = dict(self.base[name], base=name), 4 if self.base[name]['kind'] == 'whole' else 1
                    self.planned.append(name)
                    self.ask(self.rows[name])
                continue
            for wanted in ([*range(step, 5), 1] if step > 1 else [step, 1]):  # What the recording doesn't have, or the server refused, is passed over.
                row = self.variant(name, wanted)
                if row and row['name'] not in self.refused:
                    self.rows[row['name']], self.at[row['name']] = row, wanted
                    self.planned.append(row['name'])
                    self.ask(row)
                    break

    def ready(self, asked):
        gone = [name for name in self.planned if asked.get(name, '').startswith('refused')]
        self.refused.update(gone)
        self.planned = [name for name in self.planned if name not in gone]
        return [name for name in self.planned if asked.get(name) == 'ready']

    def take(self, names):
        """These are played now. Returns how many tasks were never played before."""
        new = sum(self.used[self.rows[name]['base']] == 0 for name in names)
        self.used.update(self.rows[name]['base'] for name in names)
        self.planned = [name for name in self.planned if name not in names]
        return new

    def record(self, names, results):
        """``results``: successes and tries of each. Moves the groups' distances; returns what moved."""
        moved = {}
        for name, (won, of) in zip(names, results):
            group = group_of(self.rows[name])
            if self.at[name] == self.now(group):
                self.tries.setdefault(group, []).append([won, of])
        for group, tries in self.tries.items():
            won, of = np.sum(tries, 0) if tries else (0, 0)
            if group.startswith('finish'):
                continue
            now = self.now(group)
            step = 0 if of < ENOUGH else 1 if won / of > FAR and now < 4 else -1 if won / of < NEAR and now > 0 else 0
            if step:
                self.level[group], self.tries[group] = now + step, []
                moved[group] = f'{LADDER[now]} -> {LADDER[now + step]}'
            else:
                self.tries[group] = tries[-6:]
        return moved
