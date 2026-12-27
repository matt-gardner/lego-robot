"""What the arm touches during an episode, noted beside the physics: only reads ``current_arm_contacts``, which the recorder itself reads after every tick."""

EVERY, MOST = 5, 400  # Ticks between two looks (10 ms); changes kept.


class Touches:
    """``rows``: ``[tick, [[link, piece, overlap in micrometres], ...]]`` whenever the set of touching pairs changes. ``piece`` counts from 0 like a command's target; -1 is the table or a wall.

    The engine lists overlapping pairs only and gives no contact point, so a resting contact can be missing for a moment.
    """

    def __init__(self, recorder):
        self.rows, self.before, self.cut, self.error, measure = [], None, 0, None, recorder._measure

        def measured():
            measure()
            if len(recorder.requested) % EVERY == 0:
                self.look(len(recorder.requested), recorder.world)

        recorder._measure = measured  # On this episode's own copy of the recorder; the prepared start keeps its method.

    def look(self, tick, world):
        if self.error:
            return
        try:
            deepest = {}
            for link, body, gap, *_ in world.current_arm_contacts():
                pair = int(link), int(body) - 1
                deepest[pair] = max(deepest.get(pair, 0.), -float(gap) * 1e6)
        except Exception as error:  # Notes are never worth an episode.
            self.error = f'{type(error).__name__}: {error}'
            return
        if set(deepest) != self.before:
            self.before = set(deepest)
            if len(self.rows) < MOST:
                self.rows.append([tick, [[*pair, round(depth, 1)] for pair, depth in sorted(deepest.items())]])
            else:
                self.cut += 1

    def told(self):
        return dict(every_ticks=EVERY, rows=self.rows, cut=self.cut, error=self.error)
