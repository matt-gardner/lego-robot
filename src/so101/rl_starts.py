"""Which moment of a recording each RL group starts from, moving earlier as the policy gets better.

A start is one saved state: a recording, the seconds before a command's last action begins, and a small offset beside
the path. Every command has a front, the earliest time it is ready to learn from. Most groups start there, some later
where it already succeeds more often, and a few at the very beginning.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass, field

import numpy as np

STEP_S = .25
WINDOW = 64  # Episodes at the front that decide whether it moves.
LOW, HIGH = .3, .7


@dataclass(frozen=True)
class Start:
    name: str
    command: str
    recording: str
    before_s: float  # Seconds before the command's last action begins; None for the recording's own start.
    offset_mm: int = 0


@dataclass
class Front:
    """How early one command starts now. ``earliest`` is where its recordings allow no more."""
    before_s: float
    earliest: float
    latest: float = 0.
    seen: deque = field(default_factory=lambda: deque(maxlen=2 * WINDOW))
    moves: list = field(default_factory=list)

    def record(self, outcomes):
        self.seen.extend(bool(outcome) for outcome in outcomes if outcome is not None)

    def decide(self, update):
        """After a whole update: move by one step if the last ``WINDOW`` episodes or more are outside the band."""
        if len(self.seen) < WINDOW:
            return
        rate = sum(self.seen) / len(self.seen)
        there = self.before_s + (STEP_S if rate > HIGH else -STEP_S if rate < LOW else 0.)
        there = min(max(there, self.latest), self.earliest)
        if there != self.before_s:
            self.moves.append(dict(update=update, success=rate, before=self.before_s, after=there))
            self.before_s = there
            self.seen.clear()  # What was measured belongs to the old place.


class Curriculum:
    """Chooses starts for one update after another and remembers how often each was used."""

    def __init__(self, starts, fronts, seed, most_uses=3, easier=.2, whole=.05):
        if easier + whole >= 1 or len({start.name for start in starts}) != len(starts):
            raise ValueError('shares must leave room for the front, and every start needs its own name')
        self.starts, self.fronts, self.most_uses, self.easier, self.whole = list(starts), fronts, most_uses, easier, whole
        self.kinds = ['front', *(['easier'] if easier else []), *(['whole'] if whole else [])]  # In the order in which one stands in for another.
        self.rng, self.used, self.groups = np.random.default_rng(seed), Counter(), []

    def place(self, start):
        """'front', 'easier', 'whole', or None for a start that is too early now."""
        front = self.fronts[start.command].before_s
        if start.before_s is None:
            return 'whole'
        if abs(start.before_s - front) <= STEP_S / 2:
            return 'front'
        return 'easier' if start.before_s < front else None

    def choose(self, count):
        """``count`` different starts, the least used first within each kind, and the kinds in their shares."""
        kinds = {kind: [start for start in self.starts if self.used[start.name] < self.most_uses and self.place(start) == kind]
                 for kind in self.kinds}
        chosen = []
        for draw in self.rng.random(count):
            kind = 'whole' if draw < self.whole else 'easier' if draw < self.whole + self.easier else 'front'
            left = next((kinds[k] for k in (kind, *self.kinds) if kinds[k]), None)
            if left is None:
                raise RuntimeError('every start has been used as often as allowed; prepare more')
            fewest = min(self.used[start.name] for start in left)
            least = [start for start in left if self.used[start.name] == fewest]
            # Beside the path as often as on it, however many of each were prepared.
            halves = [half for half in ([s for s in least if s.offset_mm], [s for s in least if not s.offset_mm]) if half]
            half = halves[self.rng.integers(len(halves))]
            start = half[self.rng.integers(len(half))]
            left.remove(start)
            self.used[start.name] += 1
            chosen.append(start)
        return chosen

    def record(self, chosen, update):
        """The outcomes of a whole update, as ``(start, outcomes)`` per group. Only then may a front move, so that every group counts for the place it was chosen for."""
        for start, outcomes in chosen:
            known, place = [bool(outcome) for outcome in outcomes if outcome is not None], self.place(start)
            self.groups.append(dict(update=update, start=start.name, place=place, successes=sum(known), episodes=len(known), errors=len(outcomes) - len(known)))
            if place == 'front':
                self.fronts[start.command].record(outcomes)
        for front in self.fronts.values():
            front.decide(update)

    def ready(self, count):
        """Whether ``count`` starts can be chosen now, at least half of them at a front."""
        places = [self.place(start) for start in self.starts if self.used[start.name] < self.most_uses]
        return sum(place in self.kinds for place in places) >= count and places.count('front') >= count / 2

    def summary(self, update):
        """The update's groups by place, and the share that was mixed. Only those teach."""
        rows = [row for row in self.groups if row['update'] == update]
        mixed = [row for row in rows if 0 < row['successes'] < row['episodes']]
        by = {place: [sum(row['successes'] for row in rows if row['place'] == place), sum(row['episodes'] for row in rows if row['place'] == place)] for place in sorted({row['place'] or 'left behind' for row in rows})}
        return dict(groups=len(rows), mixed=len(mixed), mixed_share=len(mixed) / max(len(rows), 1), successes=by, errors=sum(row['errors'] for row in rows),
                    fronts={command: front.before_s for command, front in self.fronts.items()}, most_used=max(self.used.values(), default=0))

    def state(self):
        return dict(used=dict(self.used), groups=self.groups, rng=self.rng.bit_generator.state,
                    fronts={command: dict(asdict(front), seen=list(front.seen)) for command, front in self.fronts.items()})

    def restore(self, state):
        self.used, self.groups = Counter(state['used']), list(state['groups'])
        self.rng.bit_generator.state = state['rng']
        self.fronts = {command: Front(**{**front, 'seen': deque(front['seen'], maxlen=2 * WINDOW)}) for command, front in state['fronts'].items()}
