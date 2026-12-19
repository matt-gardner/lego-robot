"""Count-only CPU diagnostic using production projection; never write a geometry cache."""
import argparse
import collections
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from so101.control_model.dense_tape import read, write
from so101.control_model import live_amodal as amodal
from so101.live_dense_photo import PROFILES


def frame_statuses(g, scene, frames):
    # Instrument only this offline process. Delegate all acceptance/range checks to production.
    project = amodal.project
    status = {}

    def counted(points, origin, basis, focal, role, *, signed):
        depth = -np.einsum('ij,j->i', points-origin, basis[:, 2], optimize=False)
        try:
            box = project(points, origin, basis, focal, role, signed=signed)
        except amodal.UnrepresentableProjection:
            if depth.min() > .001 or depth.max() < -.001:
                status[role] = 'outside_command_schema'
            elif depth.min() < 0 < depth.max():
                status[role] = 'crossing'
            else:
                status[role] = 'zero_or_near'
            raise
        status[role] = 'known_behind' if depth.max() < -.001 else 'known_front'
        return box

    result = []
    with patch.object(amodal, 'project', counted):
        for frame in frames:
            status.clear()
            boxes = g.boxes(scene, frame, allow_missing=True, signed=True)
            assert len(boxes) == len(status)
            result.append(status.copy())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run', type=Path); a = p.parse_args()
    cat = read(a.run/'collection/collection.json'); doc = {}
    with np.load(PROFILES/'dense_arm_visual_v1.npz') as z:
        rig = json.loads(z['meta'].item())
    for subset in ('train_segments', 'validation_segments'):
        stats = collections.defaultdict(collections.Counter)
        for path in cat[subset]:
            ep = Path(path); md = read(ep/'episode.json'); raw = Path(md['dense_recording']); frozen = read(raw/'frozen_command_source.json')
            r = stats[md['task']]; rows = [json.loads(line) for line in (ep/'frames.jsonl').read_text().splitlines()]; goal = None
            if md['task'] in ('push', 'place'):
                xy = frozen['goal_xy']; xy = list(map(float, xy.split(','))) if isinstance(xy,str) else xy; goal = np.array([*xy, -.003])
            with np.load(raw/'episode.npz') as z:
                s = SimpleNamespace(target_index=int(z['target']), target_part=frozen['target_part'], _links=z['links'], _bodies=z['bodies'], _rig=rig, goal=goal, phrase=md['task'])
            statuses = frame_statuses(amodal.LiveAmodal(raw,s), s, [row['source_frame'] for row in rows]); offsets = cat['simulated_amodal_segments'][path]['eligible_offsets']
            for i in offsets:
                current = statuses[i].values(); fut = statuses[i+1:i+51]; assert len(fut)==50
                complete = all(k.startswith('known_') for k in current)
                r['action_starts'] += 1; r['current_complete'] += complete; r['incomplete_current'] += not complete
                r['behind_recovers_current_complete'] += complete and 'known_behind' in current
                old = all(k=='known_front' for q in statuses[i:i+51] for k in q.values()); r['old_full_windows'] += old
                r['any_future_mask'] += any(not k.startswith('known_') for q in fut for k in q.values())
                for label, sequence in [('current',[statuses[i]]), ('future',fut)]:
                    for q in sequence:
                        for role, k in q.items(): r[f'{label}.{role}.{k}'] += 1
        doc[subset] = stats
    write(a.run/'coverage.json',doc); print(json.dumps(doc))
if __name__=='__main__':main()
