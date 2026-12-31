"""The states in which a policy decided, so that a planner can go on from a failed attempt without replaying it.

Each is kept as a ``PreparedStart``, the format the server's own starts have: ``ArmUnpickler(file, arm).load()``, then ``Slot().begin(it)``
continues at exactly that decision, with all that was measured before. Only reads the episode; its motion stays the same.
"""
import copy
import io
import json
import os
import tempfile
import zlib

import numpy as np

from so101.episodes import ArmPickler, ArmUnpickler, PreparedStart, _own

TICKED = 'q', 'dq', 'requested', 'applied'  # The recorder's lists with one row per tick.
MOST_MB = 400  # Of one attempt, packed. Beyond it the oldest states stay and no new ones come.


class Moments:
    def __init__(self, arm, start, folder=None):
        """States wait in a nameless file in ``folder``, on a local disk: a hundred of a big pile would take 400 MB of memory in every process."""
        self.arm, self.start, self.kept, self.bytes, self.error = arm, start, [], 0, None
        self.file = tempfile.TemporaryFile(dir=folder)  # Gone with this object, also if the process is killed.

    def keep(self, trial):
        """Call when the policy is about to be asked."""
        if self.error or self.bytes > MOST_MB * 1e6:
            return
        try:
            tick = len(trial.demo.recorder.requested)
            if self.kept and self.kept[-1][0] == tick:  # Asked again after a refused request.
                return
            packed = zlib.compress(frozen(self.arm, self.start, trial, tick), 1)
            self.file.seek(self.bytes)  # Where the last complete one ends.
            self.file.write(packed)
            self.file.flush()
        except Exception as error:  # Notes are never worth an episode.
            self.error = f'{type(error).__name__}: {error}'
            return
        self.kept.append((tick, len(packed)))
        self.bytes += len(packed)

    def write(self, path):
        """``path``: one line of JSON with the ticks and lengths, then the packed states one after the other. Complete as soon as it has its name."""
        part = path.with_name(path.name + '.part')
        with part.open('wb') as file:
            file.write(json.dumps(dict(ticks=[tick for tick, _ in self.kept], bytes=[size for _, size in self.kept], error=self.error)).encode() + b'\n')
            self.file.seek(0)
            left = self.bytes
            while left:
                piece = self.file.read(min(left, 1 << 20))
                if not piece:
                    raise OSError('the kept states are cut short')
                file.write(piece)
                left -= len(piece)
        os.replace(part, path)


def frozen(arm, start, trial, tick):
    """``trial`` as it stands, as a start of its own. The running one is not changed."""
    made = object.__new__(PreparedStart)
    made.late, made.state = dict(start.late, tick=tick), trial.demo.world.save()
    made.lead_limit = getattr(start, 'lead_limit', None)  # Older starts have none.
    made.trial = copy.copy(trial)
    made.trial.demo = copy.copy(trial.demo)
    made.trial.demo.recorder = recorder = copy.copy(trial.demo.recorder)
    for thing in (made.trial, recorder):
        for name, value in vars(thing).items():
            setattr(thing, name, _own(value))
    vars(recorder).pop('_measure', None)  # What ``Touches`` puts around it belongs to the running episode.
    made.trial.demo.world = recorder.world = None
    for name in TICKED:  # One array packs far faster than thousands of small ones.
        if hasattr(recorder, name):
            setattr(recorder, name, np.asarray(getattr(recorder, name), float))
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
        made = ArmUnpickler(io.BytesIO(zlib.decompress(file.read(head['bytes'][number]))), arm).load()
    for name in TICKED:
        if hasattr(made.trial.demo.recorder, name):
            setattr(made.trial.demo.recorder, name, list(getattr(made.trial.demo.recorder, name)))
    return made
