"""Does the loader leave out the roll where no_early_roll.py says so, and only there? Real windows of the large set of corrections, places before and after their piece is in view. One renderer, a minute of GPU. usage: test_roll_windows.py round-rlN      environment WEIGHTS"""
import json
import os
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main():
    from so101.control_model.blind_grasps import first_good_frames
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    import no_early_roll
    name, root = sys.argv[1], Path(os.environ['LEGO_ROOT'])
    old = first_good_frames([W / f'blind-{name}/{part}.json' for part in ('corrections', 'ordinary')])
    blind = no_early_roll.add(dict(old), name)
    norm = json.loads((root / 'outputs' / os.environ['WEIGHTS'] / 'metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()

    def make(where):
        found = EntityTrajectoryDataset(where, 50, 4, 4, normalization=norm, excluded_sources=(), wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.blind_grasps, found.untaught_moments, found.cut_pauses, found.open_table = True, blind, {}, True, .5
        return found
    batches = CorrectionBatches(root / f'data/corrections/{name}/sft', make, workers=1, renderer={'samples': 256})
    try:
        snapshot, by = batches.snapshot, {}
        seen = {rid for rid, row in json.loads((W / 'place-seen-corrections.json').read_text()).items() if row['blind']}
        for key, (_, task, segment, _, _) in snapshot.data.items():
            rid = snapshot.segments[segment][0]['recording_id']
            if task == 'place' and rid in seen:
                early = int(key.rsplit(':', 1)[1]) < blind[rid]
                by.setdefault((early, rid not in old), []).append((key, rid))
        rng, wanted = np.random.default_rng(0), []
        for kind, own in sorted(by.items()):
            wanted += [(own[i], kind) for i in rng.choice(len(own), 6, replace=False)]
        print('windows of places that turn before they see:', {f"{'before' if early else 'after'} seeing": len(own) for (early, _), own in sorted(by.items())})
        batches.windows.draw = lambda count: [key for (key, _), _ in wanted][:count]
        batch = batches.batch(len(wanted))
        said = batch['roll_taught'].tolist()
        actions, last = batch['actions'].numpy(), batch['history_action'][:, -1].numpy()
        for ((key, rid), (early, _)), taught, a in zip(wanted, said, actions):
            print(f"{'before' if early else 'after ':6} frame {key.rsplit(':', 1)[1]:>4}, seen from {blind[rid]:>4} | roll taught {taught} | roll in the target moves by {np.ptp(a[:, 4]):.3f}, the shoulder by {np.ptp(a[:, 1]):.3f}")
        good = all(taught != early for (_, (early, _)), taught in zip(wanted, said))
        print('AS WANTED' if good else 'WRONG', '| pictures', tuple(batch['images'].shape))
    finally:
        batches.close()


if __name__ == '__main__':
    main()
