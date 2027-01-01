"""OPEN_TABLE: the same windows with and without walls. Only the background may change; labels, masks of the piece and actions stay. Uses the renderer for some seconds. usage: test_open_table.py round-rlN"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import lie_probe as l
import os
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']  # lie_probe puts the older code first.


def main():
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    statistics = json.loads((l.ROOT / 'outputs/night-2/weights-1006/metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen, made = Errors(), []

    def make(root):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask = True
        made.append(found)
        return found
    batches = CorrectionBatches(l.ROOT / f'data/corrections/{sys.argv[1]}/sft', make, seed=0, workers=1, renderer={'samples': 256})
    try:
        early = sorted(batches.snapshot.data, key=lambda k: (int(k.rsplit(':', 1)[1]), k))[:400]  # The hand still level: only then the walls are in the picture.
        level = []
        for k in np.random.default_rng(4).permutation(sorted(batches.snapshot.data)):
            f, view = int(k.rsplit(':', 1)[1]), batches.snapshot.view
            q = np.degrees(view.trajectory(view.report['recordings'][batches.snapshot.segments[batches.snapshot.data[k][2]][0]['recording_id']]['trajectory'])['joint_positions_rad'][f])
            if np.abs(q[1:4]).sum() < 60:
                level.append(str(k))
            if len(level) == 24:
                break
        keys, got = level, {}
        for share in (0., 1., 0.):
            made[0].open_table, batches.batches = share, 0
            got.setdefault(share, []).append(batches.packets(keys))
        for name, one, two in (('walls twice', got[0.][0], got[0.][1]), ('walls against open', got[0.][0], got[1.][0])):
            changed, other, most = [], set(), []
            for a, b in zip(one, two):
                pixels = np.abs(np.asarray(a['sample']['images'], float) - np.asarray(b['sample']['images'], float))
                most.append(int(pixels.max()))
                changed.append(float((pixels.reshape(3, 240, 320).max(0) > 12).mean()))
                for k, v in a['sample'].items():
                    if isinstance(v, torch.Tensor) and k != 'images' and not torch.equal(v, b['sample'][k]):
                        other.add((k, round(float((v.float() - b['sample'][k].float()).abs().max()), 4)))
            print(name, '| largest change of a level', sorted(most), '| share of pixels changed, per window', np.round(sorted(changed), 3).tolist(), '| other inputs or targets that differ', sorted(other))
    finally:
        batches.close()


if __name__ == '__main__':
    main()
