"""The states in which a policy decided, so that a planner can go on from a failed attempt without replaying it.

Each is kept as a ``PreparedStart``, the format the server's own starts have: ``load`` gives it back, then ``Slot().begin(it)`` continues
at exactly that decision, with all that was measured before. Only reads the episode; its motion stays the same.

What all states of an attempt have in common is written once: the scene with the shapes of all pieces, and what the recorder wrote down tick
by tick, of which each state has the beginning. Files from before that, in which every state was complete, can be read too.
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
GROWING = *TICKED, 'tick_phase', 'step_seconds', 'observations'  # Its lists that only ever grow at the end.
MOST_MB = 400  # Of one attempt, packed. Beyond it the oldest states stay and no new ones come.


class Moments:
    def __init__(self, arm, start, folder=None, every=1):
        """States wait in a nameless file in ``folder``, on a local disk, not in memory. After one that is kept, decisions less than ``every`` ticks later are not."""
        self.arm, self.start, self.every, self.kept, self.bytes, self.error = arm, start, every, [], 0, None
        self.file = tempfile.TemporaryFile(dir=folder)  # Gone with this object, also if the process is killed.
        self.recorder = self.scene = None

    def keep(self, trial):
        """Call when the policy is about to be asked."""
        if self.error or self.bytes > MOST_MB * 1e6:
            return
        try:
            tick = len(trial.demo.recorder.requested)
            if self.kept and tick - self.kept[-1][0] < self.every:  # Also when asked again after a refused request.
                return
            self.recorder, self.scene = trial.demo.recorder, getattr(trial.demo, 'scene', None)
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
        """``path``: one line of JSON with the ticks and lengths, then what is common to all, then the packed states one after the other. Complete as soon as it has its name.

        Call while the recorder still has all it had at the last state."""
        common = io.BytesIO()
        lists = {name: getattr(self.recorder, name) for name in GROWING if hasattr(self.recorder, name)}
        ArmPickler(common, self.arm).dump(dict(scene=self.scene, lists={name: np.asarray(value, float) if name in TICKED else [_plain(row) for row in value] if name == 'observations' else value for name, value in lists.items()}))
        common = zlib.compress(common.getvalue(), 1)
        part = path.with_name(path.name + '.part')
        with part.open('wb') as file:
            file.write(json.dumps(dict(ticks=[tick for tick, _ in self.kept], bytes=[size for _, size in self.kept], common=len(common), error=self.error)).encode() + b'\n')
            file.write(common)
            self.file.seek(0)
            left = self.bytes
            while left:
                piece = self.file.read(min(left, 1 << 20))
                if not piece:
                    raise OSError('the kept states are cut short')
                file.write(piece)
                left -= len(piece)
        os.replace(part, path)


def _plain(row):
    """An observation with arrays for the engine's nested lists, as ``PreparedStart`` has them; they pack far faster."""
    time, phase, *values = row
    return time, phase, *(np.asarray(value, float) for value in values)


class _Pickler(ArmPickler):
    def __init__(self, file, arm, scene):
        super().__init__(file, arm)
        self.scene = scene

    def persistent_id(self, value):
        return 'scene' if value is self.scene and value is not None else super().persistent_id(value)


class _Unpickler(ArmUnpickler):
    def __init__(self, file, arm, scene):
        super().__init__(file, arm)
        self.scene = scene

    def persistent_load(self, name):
        return self.scene if name == 'scene' else super().persistent_load(name)


def frozen(arm, start, trial, tick):
    """``trial`` as it stands, as a start of its own, but for what ``write`` adds: of the lists that grow only the lengths. The running one is not changed."""
    made = object.__new__(PreparedStart)
    made.late, made.state = dict(start.late, tick=tick), trial.demo.world.save()
    made.lead_limit = getattr(start, 'lead_limit', None)  # Older starts have none.
    made.trial = copy.copy(trial)
    made.trial.demo = copy.copy(trial.demo)
    made.trial.demo.recorder = recorder = copy.copy(trial.demo.recorder)
    lengths = {name: len(vars(recorder).pop(name)) for name in GROWING if name in vars(recorder)}
    for thing in (made.trial, recorder):
        for name, value in vars(thing).items():
            setattr(thing, name, _own(value))
    vars(recorder).pop('_measure', None)  # What ``Touches`` puts around it belongs to the running episode.
    made.trial.demo.world = recorder.world = None
    file = io.BytesIO()
    _Pickler(file, arm, getattr(trial.demo, 'scene', None)).dump((made, lengths))
    return file.getvalue()


def ticks(path):
    with path.open('rb') as file:
        return json.loads(file.readline())['ticks']


def load(path, arm, tick):
    """The state at one of the ``ticks`` as a ``PreparedStart``."""
    with path.open('rb') as file:
        head = json.loads(file.readline())
        number = head['ticks'].index(tick)
        common = ArmUnpickler(io.BytesIO(zlib.decompress(file.read(head['common']))), arm).load() if 'common' in head else None
        file.seek(sum(head['bytes'][:number]), os.SEEK_CUR)
        packed = io.BytesIO(zlib.decompress(file.read(head['bytes'][number])))
    if common is None:
        made = ArmUnpickler(packed, arm).load()
        for name in TICKED:
            if hasattr(made.trial.demo.recorder, name):
                setattr(made.trial.demo.recorder, name, list(getattr(made.trial.demo.recorder, name)))
        return made
    made, lengths = _Unpickler(packed, arm, common['scene']).load()
    for name, length in lengths.items():
        rows = common['lists'][name][:length]
        if len(rows) != length:
            raise ValueError(f'{path.name}: {name} is shorter than at tick {tick}')
        setattr(made.trial.demo.recorder, name, list(rows))
    return made
