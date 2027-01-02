"""Which tasks a GRPO update plays, and from where: the starting point follows success.

Further back when a kind goes well, closer when it does not, for each kind by itself. Kinds: place ordinary / place piece far /
place goal far / grasp / push / view. Levels: some seconds before the grip, and rest. Most starts are at their kind's level, some one step to
either side. Of every ten in the order of the list a fixed number begins from rest, whatever the levels say, because that is what
someone does who gives the robot an order. Also for a place closer means before the grip, never with the piece in the hand; for a
push before its last stroke, for a view before it is held.

The list says which tasks and in which order; here it is decided from where. Level and tries of each kind are in the run's state."""
from collections import Counter
from dataclasses import dataclass
import time

import numpy as np

KINDS = ('place ordinary', 'place piece far', 'place goal far', 'grasp', 'push', 'view')
COUNTS_FROM = dict(place=('close', 0), grasp=('close', 0), push=('push', -1), view=('view', 0))  # The phase of a recording, and which time it begins, that the seconds of a level are counted back from.
GIVE_WAY_S = 180.


@dataclass(frozen=True)
class StartRule:
    on: bool = True  # Off: every row begins as the list says.
    levels: tuple = (1.5, 2.5, 3.5, 'rest')  # Seconds before what counts: the grip, the last stroke of a push, the hold of a view. The recordings take some 4.5 s from rest to the grip, 3 s to the hold of a view.
    begin: tuple = ('rest', 'rest', 3.5, 'rest', 'rest', 'rest')  # Of the six KINDS, where a new run begins.
    further_over: float = .8
    closer_under: float = .35
    enough_tries: int = 48  # At the level since the last move. The eight tries of a start hang together, so this is six starts.
    newest_starts: int = 8  # Only these count.
    to_each_side: float = .15
    from_rest_of_ten: int = 5

    def __post_init__(self):
        if len(self.begin) != len(KINDS) or any(level not in self.levels for level in self.begin) or self.levels[-1] != 'rest' or list(self.levels[:-1]) != sorted(self.levels[:-1]):
            raise ValueError('levels go from the closest to rest, and every kind begins at one of them')
        if not 0 <= self.closer_under < self.further_over <= 1 or not 0 <= self.to_each_side <= .5 or not 0 <= self.from_rest_of_ten <= 10:
            raise ValueError('the start rule contradicts itself')


def group_of(row):
    """By the measured distances, not by a list's name: the told piece stands 28 cm or more from the robot; only the goal is 27 cm or more away; or the ordinary range."""
    if row['command'] in ('grasp', 'push', 'view'):
        return row['command']
    if row['command'] != 'place':
        raise ValueError(f"no kind for {row['command']}")
    if row.get('group') == 'far piece' or (row.get('piece_mm') or 0) >= 280:
        return 'place piece far'
    return 'place goal far' if row.get('group') == 'far goal' or (row.get('goal_mm') or 0) >= 270 else 'place ordinary'


class Starts:
    """``load(row)``: the row's recording. ``ask(row)``: has the play server prepare it. ``ahead``: how many are in preparation."""

    def __init__(self, load, ask, rule=StartRule(), state=None, ahead=20):
        state = state or {}
        self.load, self.ask, self.rule, self.ahead = load, ask, rule, ahead
        self.used = Counter(state.get('used', {}))
        self.level = {k: v for k, v in state.get('level', {}).items() if k in KINDS}
        self.tries = {k: [list(t) for t in v] for k, v in state.get('tries', {}).items() if k in KINDS}
        self.base, self.rows, self.at, self.planned, self.refused = {}, {}, {}, [], set()
        self.place = self.rested = 0  # Within the ten that is being planned: how many so far, and how many of them from rest.
        self.known, self.heard = {}, time.monotonic()  # What the server said about the planned ones, and when that last changed.

    def state(self):
        return dict(used=dict(self.used), level=self.level, tries=self.tries)

    def add(self, row):
        self.base[row['name']] = row

    def now(self, kind):
        return self.level.get(kind, self.rule.levels.index(self.rule.begin[KINDS.index(kind)]))

    def _from(self, row, step):
        """The row from that level, or None if its recording does not have it."""
        from so101.policy_trial import start_tick

        level = self.rule.levels[step]
        if level == 'rest':
            return dict(row, base=row['name'], kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0))
        phase, occurrence = COUNTS_FROM[row['command']]
        trajectory, late = self.load(row), dict(phase=phase, offset_s=-level, occurrence=occurrence)
        try:
            first = next(str(phase) for phase in trajectory['tick_phase'] if phase != 'settle')
            if start_tick(trajectory, **late) <= start_tick(trajectory, first, .034):
                return None
        except ValueError:
            return None
        return dict(row, name=f"{row['name']}_{str(level).replace('.', '-')}s", base=row['name'], late=late, before_s=level, kind='late', test_kind='late')

    def plan(self, rng):
        """Keeps enough starts in preparation: what was played least first, in the order of the list."""
        rule, top, busy = self.rule, len(self.rule.levels) - 1, {self.rows[name]['base'] for name in self.planned}
        for name in sorted((name for name in self.base if name not in busy and name not in self.refused), key=lambda name: self.used[name]):
            if len(self.planned) >= self.ahead:
                break
            row, chance = self.base[name], rng.random()
            if not rule.on:
                made, at = dict(row, base=name), top if row['kind'] == 'whole' else None
            else:
                step = self.now(group_of(row)) + (-1 if chance < rule.to_each_side else 1 if chance < 2 * rule.to_each_side else 0)
                step = int(np.clip(step, 0, top))
                if rule.from_rest_of_ten - self.rested >= 10 - self.place:  # All that are left of this ten are needed for the share from rest.
                    step = top
                made, at = next((found, k) for k in range(step, top + 1) if (found := self._from(row, k)))
            if made['name'] in self.refused:
                continue
            self.rows[made['name']], self.at[made['name']] = made, at
            self.planned.append(made['name'])
            self.place, self.rested = self.place + 1, self.rested + (at == top)
            if self.place == 10:
                self.place = self.rested = 0
            self.ask(made)

    def ready(self, asked):
        """``asked``: {name: 'asked', 'ready' or 'refused: why'}. With the rule on only what is ready without a gap, so that the tens stay whole: starts from rest are prepared sooner and would crowd out the others.

        But nobody waits forever: where the server has answered nothing for ``GIVE_WAY_S`` and a start without an answer stands before ready ones, it goes."""
        known = {name: asked[name] for name in self.planned if asked.get(name, 'asked') != 'asked'}
        if known != self.known:
            self.known, self.heard = known, time.monotonic()
        if time.monotonic() - self.heard > GIVE_WAY_S and known:
            last = max(self.planned.index(name) for name in known)
            stuck = [name for name in self.planned[:last] if name not in known]
            if stuck:
                print(time.strftime('%T'), f'STARTS WITHOUT AN ANSWER for {GIVE_WAY_S:.0f} s give way to ready ones: {stuck}', flush=True)
                self.refused |= set(stuck)
                self.planned = [name for name in self.planned if name not in stuck]
        gone = {name for name in self.planned if asked.get(name, '').startswith('refused')}
        self.refused |= gone
        self.planned = [name for name in self.planned if name not in gone]
        found = []
        for name in self.planned:
            if asked.get(name) == 'ready':
                found.append(name)
            elif self.rule.on:
                break
        return found

    def take(self, names):
        """These are played now. Returns how many of the tasks were never played before."""
        new = sum(self.used[self.rows[name]['base']] == 0 for name in names)
        self.used.update(self.rows[name]['base'] for name in names)
        self.planned = [name for name in self.planned if name not in names]
        return new

    def from_rest(self, name):
        return self.rows[name]['kind'] == 'whole'

    def record(self, names, results):
        """``results``: successes and tries of each start. Moves the levels; returns what moved."""
        if not self.rule.on:
            return {}
        rule, moved = self.rule, {}
        for name, (won, of) in zip(names, results, strict=True):
            kind = group_of(self.rows[name])
            if self.at[name] == self.now(kind):
                self.tries.setdefault(kind, []).append([won, of])
        for kind, tries in self.tries.items():
            newest = tries[-rule.newest_starts:]
            won, of = np.sum(newest, 0) if newest else (0, 0)
            now = self.now(kind)
            step = 0 if of < rule.enough_tries else 1 if won / of > rule.further_over and now < len(rule.levels) - 1 else -1 if won / of < rule.closer_under and now > 0 else 0
            self.tries[kind] = [] if step else newest
            if step:
                self.level[kind] = now + step
                moved[kind] = f'{rule.levels[now]} -> {rule.levels[now + step]} ({won} of {of})'
        return moved

    def words(self):
        """For the log: each kind's level, and successes and tries there since the last move."""
        return {kind: [self.rule.levels[self.now(kind)], *(int(v) for v in (np.sum(self.tries[kind], 0) if self.tries.get(kind) else (0, 0)))] for kind in KINDS} if self.rule.on else None
