"""Choose source-time windows BEFORE rendering. Only interval IDs, never render targets, enter this index."""
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import itertools

import numpy as np

HORIZON = 50


class WindowIntervals:
    """Identity of each recorded observation interval, shared by recordings of the same motion and command.

    Two windows conflict when they cover a common interval, including intervals
    another recording of the same pile repeats exactly (for example a common
    prefix). Recordings with another command, target or goal never conflict: the
    policy sees a different instruction, so they are different examples.
    ``windows`` maps window ID to ``(recording name, first frame)``.
    """

    def __init__(self, view, windows, joined=None):
        """``joined`` is the result of an earlier comparison of the same view, see ``view_rows``."""
        self.windows = windows
        self.parent = {}
        if joined is not None:
            self.parent = {(a, i): (b, j) for a, i, b, j in joined}
            return
        report = view.report
        names = {}
        for name, _ in windows.values():
            doc = view.trajectory(name).doc
            names.setdefault(doc['pile_id'], {})[doc['recording_id']] = name
        prefixes = defaultdict(list)
        for row in report['prefix_audit']:
            prefixes[row['child']].append(row)
        for members in names.values():
            if len(members) > 1:
                self._join_pile(view, members, prefixes)

    def _join_pile(self, view, members, prefixes):
        trajectories = {name: view.trajectory(name) for name in members.values()}
        # Compare native-rate joints only when every recording of the pile has them.
        native = all('tick_joint_positions_rad' in t for t in trajectories.values())
        signatures = {name: self._signatures(t, native) for name, t in trajectories.items()}
        same = lambda a, b: trajectories[a].command == trajectories[b].command
        for a, b in itertools.combinations(sorted(trajectories), 2):
            if not same(a, b):
                continue
            for i, j, count in SequenceMatcher(None, signatures[a], signatures[b], autojunk=False).get_matching_blocks():
                if count >= HORIZON:
                    for k in range(count):
                        self._join((a, i + k), (b, j + k))
        for rid, child in members.items():
            for row in prefixes.get(rid, ()):
                if row['parent'] not in members:
                    raise ValueError(f"prefix parent missing from pile: {row['parent']}")
                parent = members[row['parent']]
                if not same(child, parent):
                    continue
                ticks, other = trajectories[child].observation_ticks, trajectories[parent].observation_ticks
                index = {int(t): i for i, t in enumerate(other)}
                for i, (low, high) in enumerate(zip(ticks, ticks[1:])):
                    if high <= row['prefix_end_tick'] and int(low) in index:
                        j = index[int(low)]
                        if other[j + 1] != high:
                            raise ValueError('prefix observation clocks differ')
                        self._join((child, i), (parent, j))

    @staticmethod
    def _signatures(trajectory, native):
        ticks = trajectory.observation_ticks
        joints = trajectory['tick_joint_positions_rad' if native else 'joint_positions_rad']
        poses = trajectory['body_poses_xyz_wxyz'], trajectory['arm_poses_xyz_wxyz']
        applied, requested = trajectory['applied_joint_targets_rad'], trajectory['requested_joint_targets_rad']
        result = []
        for i, (low, high) in enumerate(zip(ticks, ticks[1:])):
            digest = hashlib.sha256()
            span = slice(low, high + 1) if native else slice(i, i + 2)
            for array in (*(p[i:i + 2] for p in poses), joints[span], applied[low:high], requested[low:high]):
                digest.update(np.ascontiguousarray(array).tobytes())
            result.append(digest.digest())
        return result

    def _root(self, key):
        while key in self.parent:
            key = self.parent[key]
        return key

    def _join(self, a, b):
        a, b = self._root(a), self._root(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def intervals(self, window):
        name, frame = self.windows[window]
        return {self._root((name, i)) for i in range(frame, frame + HORIZON)}
