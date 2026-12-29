"""The piles that the play page offers, read from the shared data folder.

``prepared/index.json`` below the play folder names, for each pile, the training recording whose beginning shows how it
lies before the robot. ``scripts/prepare_play.py`` writes it. What is reserved for validation or evaluation, now or
later, is asked of the data itself again and again, so a pile that is reserved tomorrow disappears from the page.
"""
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import threading

import numpy as np

from so101.pile_catalog import digest
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory


def reserved(data):
    """Names and pile hashes that nobody may play with, as ``reserved_piles`` in scripts/collect_trajectories.py."""
    report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
    names, coming = {key.split('/')[0] for key in report['validation_segments']} | set(report.get('validation_piles', {})), upcoming_piles(data / 'sft')
    return names | set(coming), {row['pile_sha256'] for row in report['reserved_entries']} | set(coming.values())


class Piles:
    def __init__(self, data, index):
        self.data, self.index = Path(data), json.loads(Path(index).read_bytes())
        self.robot = self.data / 'robot' / self.index['robot']
        self.all = {row['pile']: row for row in self.index['piles']}
        self.lock, self.stamp, self.kept, self.free = threading.Lock(), None, OrderedDict(), []

    def rows(self):
        """``dict(pile, pieces, reach, walls)`` of every pile that may be used now."""
        with self.lock:
            files = [self.data / 'sft' / name for name in ('CURRENT.json', 'held_piles.json')]
            stamp = [path.stat().st_mtime_ns if path.exists() else None for path in files]
            if stamp != self.stamp:
                with ProcessPoolExecutor(1, multiprocessing.get_context('spawn')) as pool:  # Its 200 MB go when it ends.
                    names, hashes = pool.submit(reserved, self.data).result()
                self.free = [{key: row[key] for key in ('pile', 'pieces', 'reach', 'walls')} for row in self.index['piles'] if row['pile'] not in names and row['pile_sha256'] not in hashes]
                self.stamp = stamp
            return self.free

    def offers(self, name):
        return any(row['pile'] == name for row in self.rows())

    def record(self, name):
        """The pile as its recording begins. ``raw`` holds the catalog bytes of each distinct part by checksum."""
        with self.lock:
            if name in self.kept:
                self.kept.move_to_end(name)
                return self.kept[name]
        row = self.all[name]
        trajectory = load_trajectory(self.data / 'trajectories' / row['recording'])
        if trajectory.doc['pile_sha256'] != row['pile_sha256']:
            raise ValueError(f'{name} is another pile than when the index was made')
        raws = trajectory.pile.part_bytes
        checksums = {id(raw): digest(raw) for raw in raws}
        parts = [checksums[id(raw)] for raw in raws]
        record = dict(pile=name, pile_sha256=row['pile_sha256'], recording=row['recording'], walls=trajectory.static_boxes, parts=parts, raw=dict(zip(parts, raws)),
                      names=[part.get('provenance', {}).get('description') or part['part_id'] for part in trajectory.parts], poses=np.array(trajectory['body_poses_xyz_wxyz'][0], float))
        with self.lock:
            self.kept[name] = record
            while len(self.kept) > 3:
                self.kept.popitem(last=False)
        return record
