"""How many windows of new answers a second do N render workers make, each window from another answer (the worst case)? usage: render_speed.py N [WINDOWS=240]"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

W = Path(__file__).parent


def main(workers, count):
    import rl_sft
    from so101.control_model.blind_grasps import first_good_frames
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    norm = json.loads((rl_sft.ROOT / 'outputs/loop-1-fork-390/weights-880-mean/metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=rl_sft.RENDERER)
    provider.seen = Errors()

    def make(root, excluded=()):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=norm, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.open_table = True, 1.
        return found
    sizes = {p.parent.name: p.stat().st_size for p in (rl_sft.DATA / 'corrections').glob('loop-live-*/sft')}
    about = [(len(json.loads((W / f'{name}.json').read_text())), name) for name in sizes if (W / f'{name}.json').exists()]
    name = max(about)[1]
    made = CorrectionBatches(rl_sft.DATA / f'corrections/{name}/sft', make, seed=0, workers=workers, renderer=rl_sft.RENDERER, restart_bytes=int(3.4e9))
    made.bridge.ds.blind_grasps = first_good_frames([W / f'blind-{name}/corrections.json'])
    of = {}
    for key, (_, _, segment, _, _) in made.snapshot.data.items():
        of.setdefault(made.snapshot.segments[segment][0]['recording_id'], []).append(key)
    rng = np.random.default_rng(0)
    keys = [own[int(rng.integers(min(4, len(own))))] for own in of.values()]
    keys = [keys[i] for i in rng.permutation(len(keys))[:count + 32]]
    made.packets(keys[:32])  # Starting the workers does not count.
    began, packets = time.time(), 0
    for low in range(32, len(keys), 48):
        packets += len(made.packets(keys[low:low + 48]))
    print(f'RESULT {name}: {len(of)} answers, {workers} workers, {packets} windows in {time.time() - began:.0f} s = {packets / (time.time() - began):.2f} a second')
    if workers == 1:  # Is a window the same when it is made again, and how large is it?
        one, two = (made.packets(keys[:4]) for _ in range(2))
        same = all(np.array_equal(np.asarray(a['sample'][k]), np.asarray(b['sample'][k])) for a, b in zip(one, two) for k in a['sample'] if k not in ('roles', 'task'))
        print('made twice the same:', same, '| bytes', sum(np.asarray(v).nbytes for k, v in one[0]['sample'].items() if k not in ('roles', 'task')))
    made.close()


if __name__ == '__main__':
    main(int(sys.argv[1]), int((sys.argv + ['', '240'])[2] or 240))
