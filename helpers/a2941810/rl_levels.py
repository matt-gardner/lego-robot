"""THE STARTING POINT FOLLOWS SUCCESS (Matt's direction, back for grpo-2: 262ce8a1, Jan 1 23:5xZ). Further back when a kind goes well, closer when it does not, for each kind by itself.
Kinds: place ordinary / place piece far / place goal far / grasp. Levels: 1.5, 2.5 and 3.5 s before the grip, and rest. (4 and 6 s were asked for too: the recordings take only some 4.5 s from rest to the grip, so 6 s does not exist and 4 s is nearly rest.)
Over FAR of the tries at a kind's level: one further back. Under NEAR: one closer. Only after at least ENOUGH tries at that level since the last move (48, six starts: the eight tries of a start hang together); the newest WINDOW starts count.
Most starts are at the level, some one step to either side (SIDE each). Of every ten in the order of the list at least REST begin from rest, whatever the levels say: that is what Matt does in the simulator.
Also for a place closer means before the grip, never with the piece in the hand.
The list (rl_grpo2_lists.py) says which tasks, in which order; here it is decided from where. In state.pt: level and tries of each kind."""
from rl_tasks import Tasks

import numpy as np

LEVELS = (1.5, 2.5, 3.5, 'rest')
KINDS = dict(place='place ordinary', piece='place piece far', far='place goal far', grasp='grasp')
BEGIN = {'place ordinary': 3, 'place piece far': 3, 'place goal far': 2, 'grasp': 3}  # Measured in updates 6-17, from rest: 57 of 120, 82 of 176, 52 of 168 (31%: one closer), 63 of 72.
FAR, NEAR, ENOUGH, WINDOW, SIDE, REST, TEN = .8, .35, 48, 8, .15, 5, 10


def kind_of(row):
    from play_groups import group_of
    return KINDS['grasp' if row['command'] == 'grasp' else group_of(row)]


def rest(row):
    return dict(row, kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0))


class Levels(Tasks):
    """Like Tasks, but each row of the list keeps its place, and gets its starting point by its kind's level when it is planned."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.place = 0  # In the tens of the plan: how many are planned since this trainer began, and how many of this ten from rest.
        self.rested = 0
        self.level = {k: v for k, v in self.level.items() if k in BEGIN}  # The states of earlier runs have other kinds.
        self.tries = {k: v for k, v in self.tries.items() if k in BEGIN}

    def now(self, kind):
        return self.level.get(kind, BEGIN[kind])

    def at_level(self, row, step):
        """The row from that level, or None if its recording does not have it."""
        from so101.policy_trial import start_tick
        if LEVELS[step] == 'rest':
            return rest(dict(row, base=row['name']))
        trajectory, late = self.load(row), dict(phase='close', offset_s=-LEVELS[step], occurrence=0)
        try:
            first = next(str(phase) for phase in trajectory['tick_phase'] if phase != 'settle')
            if start_tick(trajectory, **late) <= start_tick(trajectory, first, .034):
                return None
        except ValueError:
            return None
        return dict(row, name=f"{row['name']}_{str(LEVELS[step]).replace('.', '-')}s", base=row['name'], late=late, before_s=LEVELS[step], kind='late', test_kind='late')

    def plan(self, rng):
        busy, top = {self.rows[name]['base'] for name in self.planned}, len(LEVELS) - 1
        free = [name for name in self.base if name not in busy and name not in self.refused]
        for name in sorted(free, key=lambda name: self.used[name]):
            if len(self.planned) >= self.ahead:
                break
            row, chance = self.base[name], rng.random()
            step = self.now(kind_of(row)) + (-1 if chance < SIDE else 1 if chance < 2 * SIDE else 0)
            step = int(np.clip(step, 0, top))
            if REST - self.rested >= TEN - self.place:  # The rest of this ten is needed for the share from rest.
                step = top
            made = next(found for found in (self.at_level(row, at) for at in range(step, top + 1)) if found)
            at = top if made['kind'] == 'whole' else LEVELS.index(made['before_s'])
            if made['name'] in self.refused:
                continue
            self.rows[made['name']], self.at[made['name']] = made, at
            self.planned.append(made['name'])
            self.place, self.rested = self.place + 1, self.rested + (at == top)
            if self.place == TEN:
                self.place = self.rested = 0
            self.ask(made)

    def ready(self, asked):
        """Only what is ready without a gap, so that the tens stay whole: starts from rest are prepared sooner and would crowd out the others."""
        every = super().ready(asked)
        for k, name in enumerate(self.planned):
            if asked.get(name) != 'ready':
                return self.planned[:k]
        return every

    def from_rest(self, name):
        return LEVELS[self.at[name]] == 'rest'

    def record(self, names, results):
        """Moves the levels; returns what moved."""
        moved = {}
        for name, (won, of) in zip(names, results):
            kind = kind_of(self.rows[name])
            if self.at[name] == self.now(kind):
                self.tries.setdefault(kind, []).append([won, of])
        for kind, tries in self.tries.items():
            won, of = np.sum(tries[-WINDOW:], 0) if tries else (0, 0)
            now = self.now(kind)
            step = 0 if of < ENOUGH else 1 if won / of > FAR and now < len(LEVELS) - 1 else -1 if won / of < NEAR and now > 0 else 0
            self.tries[kind] = [] if step else tries[-WINDOW:]
            if step:
                self.level[kind] = now + step
                moved[kind] = f'{LEVELS[now]} -> {LEVELS[now + step]} ({won} of {of})'
        return moved

    def words(self):
        """For the log: each kind's level, and its tries there since the last move (the newest WINDOW starts)."""
        return {kind: [LEVELS[self.now(kind)], *(int(v) for v in (np.sum(self.tries[kind], 0) if self.tries.get(kind) else (0, 0)))] for kind in BEGIN}
