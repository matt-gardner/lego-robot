"""The states in which a policy decided, so that a planner can go on from a failed attempt without replaying it.

Each is kept as a ``PreparedStart``, the format the server's own starts have: ``ArmUnpickler(file, arm).load()``, then ``Slot().begin(it)``
continues at exactly that decision, with all that was measured before. Only reads the episode; its motion stays the same.
"""
import io
import json
import os
import zlib

from so101.episodes import ArmPickler, ArmUnpickler, PreparedStart, _own

MOST_MB = 400  # Of one attempt, packed. Beyond it the oldest states stay and no new ones come.


class Moments:
    def __init__(self, arm, start):
        self.arm, self.start, self.kept, self.bytes, self.error = arm, start, [], 0, None

    def keep(self, trial):
        """Call when the policy is about to be asked."""
        if self.error or self.bytes > MOST_MB * 1e6:
            return
        try:
            tick = len(trial.demo.recorder.requested)
            packed = zlib.compress(frozen(self.arm, self.start, trial, tick), 1)
        except Exception as error:  # Notes are never worth an episode.
            self.error = f'{type(error).__name__}: {error}'
            return
        self.kept.append((tick, packed))
        self.bytes += len(packed)

    def write(self, path):
        """``path``: one line of JSON with the ticks and lengths, then the packed states one after the other. Complete as soon as it has its name."""
        part = path.with_name(path.name + '.part')
        with part.open('wb') as file:
            file.write(json.dumps(dict(ticks=[tick for tick, _ in self.kept], bytes=[len(packed) for _, packed in self.kept], error=self.error)).encode() + b'\n')
            for _, packed in self.kept:
                file.write(packed)
        os.replace(part, path)


def frozen(arm, start, trial, tick):
    """``trial`` as it stands, as a start of its own. The running one is not changed."""
    import copy

    made = object.__new__(PreparedStart)
    made.late, made.state, made.lead_limit = dict(start.late, tick=tick), trial.demo.world.save(), start.lead_limit
    made.trial = copy.copy(trial)
    made.trial.demo = copy.copy(trial.demo)
    made.trial.demo.recorder = recorder = copy.copy(trial.demo.recorder)
    for thing in (made.trial, recorder):
        for name, value in vars(thing).items():
            setattr(thing, name, _own(value))
    vars(recorder).pop('_measure', None)  # What ``Touches`` puts around it belongs to the running episode.
    made.trial.demo.world = recorder.world = None
    file = io.BytesIO()
    ArmPickler(file, arm).dump(made)
    return file.getvalue()


def ticks(path):
    with path.open('rb') as file:
        return json.loads(file.readline())['ticks']


def load(path, arm, tick):
    """The state at one of the ``ticks`` as a ``PreparedStart``."""
    with path.open('rb') as file:
        head = json.loads(file.readline())
        number = head['ticks'].index(tick)
        file.seek(sum(head['bytes'][:number]), os.SEEK_CUR)
        return ArmUnpickler(io.BytesIO(zlib.decompress(file.read(head['bytes'][number]))), arm).load()
