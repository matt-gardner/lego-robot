"""Rows of an SFT view, read when a window needs them, and the small table that says which windows exist.

The rows of all recordings as Python objects take about a megabyte per recording. Only the table stays in
memory. It is computed once per view and kept in ``STORE/indexes``: a view never changes, its name is its digest.
"""
from collections import OrderedDict
from collections.abc import Sequence
import json
import os
import tempfile
import threading
import weakref

from so101.sft_view import starts
from so101.simulation_corpus import validate_clean_expert

VERSION = 1  # Raise when the table's content or ``WindowIntervals`` changes.
FOCUS = {'push': {'push_lower', 'push', 'push_realign'}, 'place': {'lift', 'place_carry', 'place_lower', 'place_release'}}


class RowList(list):
    """A list that can be found again for as long as somebody uses it."""
    __slots__ = ('__weakref__',)


class RowReader:
    """Reads segments, verified by digest, and keeps the most recent ones. Safe to use from several threads."""

    def __init__(self, view, keep=64):
        self.view, self.keep, self.lock = view, keep, threading.Lock()
        self.recent, self.alive = OrderedDict(), weakref.WeakValueDictionary()

    def load(self, key):
        """The same list as long as anyone holds it, so that temporary changes by its user stay visible to all."""
        with self.lock:
            rows = self.alive.get(key)
            if rows is None:
                rows = self.alive[key] = RowList(self.view.segment(key)[1])
            self.recent[key] = rows
            self.recent.move_to_end(key)
            while len(self.recent) > self.keep:
                self.recent.popitem(last=False)
            return rows


class Rows(Sequence):
    """Stands for a segment's list of rows."""
    __slots__ = 'reader', 'key', 'length'

    def __init__(self, reader, key, length):
        self.reader, self.key, self.length = reader, key, length

    def load(self):
        return self.reader.load(self.key)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return self.load()[index]


def loaded(rows):
    """The list itself, for reading many rows or changing some for a moment."""
    return rows.load() if isinstance(rows, Rows) else rows


def _build(view):
    from .sparse_windows import WindowIntervals

    segments, windows = {}, {}
    training = set(view.report['train_segments'])
    for key, spec in view.report['segments'].items():
        episode, rows = view.segment(key)
        validate_clean_expert(episode, rows)
        offsets = spec['offsets']
        if offsets != sorted(set(offsets)) or not set(offsets) <= set(starts(rows)):
            raise ValueError(f'ineligible window start: {key}')
        focus = FOCUS.get(episode['task'], ())
        del episode['dense_recording']  # The data folder may move.
        segments[key] = dict(episode=episode, length=len(rows), entities=len(rows[0]['command_roles']), frames=[rows[i]['source_frame'] for i in offsets],
                             focus=[n for n, i in enumerate(offsets) if rows[i].get('phase') in focus])
        if key in training:
            windows.update({f"{episode['recording_sha256']}:{frame}": (spec['trajectory'], frame) for frame in segments[key]['frames']})
    joined = [[*a, *b] for a, b in WindowIntervals(view, windows).parent.items()]
    return dict(version=VERSION, revision=view.revision, segments=segments, joined=joined)


def view_table(view):
    """``segments``: what is known of each without its rows. ``joined``: the intervals recordings share."""
    folder = view.root.parents[1] / 'indexes'
    path = folder / f'{view.revision}-v{VERSION}.json'
    if not path.exists():
        folder.mkdir(exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=folder)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(_build(view), stream)
        os.chmod(name, 0o644)
        os.replace(name, path)
    table = json.loads(path.read_bytes())
    if table['version'] != VERSION or table['revision'] != view.revision or table['segments'].keys() != view.report['segments'].keys():
        raise ValueError(f'not the table of this view: {path}')
    for key, row in table['segments'].items():
        row['episode']['dense_recording'] = str(view.trajectories / view.report['segments'][key]['trajectory'])
    return table
