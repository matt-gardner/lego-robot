"""Corrections of own attempts as whole training samples for fast_mix2.py (FRESH), all their targets with them, made as dump_light.py makes the stored ones. USES THE GPU (renderer).
usage: fresh_render.py SET NAME OUT.pt [WORKERS] [look]       NAME: what the set calls its newest entries (e.g. dagger-5); blind-SET/ holds the roll lists. Per recording the window at the decision and up to four later ones, spread evenly over the next 4 s. look: only counts, no renderer."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import lie_probe as l


def main():
    from so101.control_model.blind_grasps import first_good_frames
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    name, newest, out = sys.argv[1:4]
    workers, look = int(sys.argv[4]) if len(sys.argv) > 4 else 6, 'look' in sys.argv
    statistics = json.loads((l.ROOT / 'outputs' / l.WINNER / 'metadata.json').read_text())['normalization']
    blind = first_good_frames([Path(f'blind-{name}/{part}.json') for part in ('corrections', 'ordinary')])
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()

    def make(root):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.blind_grasps = True, blind
        return found
    batches = CorrectionBatches(l.ROOT / f'data/corrections/{name}/sft', make, seed=0, workers=workers, renderer={'samples': 256})
    entries, frames = batches.snapshot.view.report['corrections'], {}
    barred = set(json.loads((l.W / 'barred-piles.json').read_text())['barred'])
    only = next((set(json.loads(Path(word[5:]).read_text())) for word in sys.argv if word.startswith('only=')), None)  # only=FILE: these recordings of the set (folder names), whatever part of it they belong to.
    for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
        rid = batches.snapshot.segments[segment][0]['recording_id']
        if entries[rid].get('newest') == newest if only is None else batches.snapshot.view.report['recordings'][rid]['trajectory'].split('/')[-1] in only:
            frames.setdefault(rid, []).append((int(key.rsplit(':', 1)[1]), key))
    recordings, jobs = batches.snapshot.view.report['recordings'], []
    for rid, own in sorted(frames.items()):
        assert recordings[rid]['trajectory'].split('/')[0] not in barred, ('barred pile', rid)
        first = entries[rid]['decision_frame']
        own = sorted(x for x in own if first <= x[0] <= first + 120)  # 30 pictures a second.
        if own:
            some_of = [0] if 'decision' in sys.argv else sorted(set(np.linspace(0, len(own) - 1, 5).round().astype(int)))  # decision: scenes of which only the moment itself is shared.
            jobs += [(own[i][1], rid, own[i][0] == first) for i in some_of]
    jobs = [jobs[i] for i in np.random.default_rng(5).permutation(len(jobs))]
    l.say(len(jobs), 'windows of', len({rid for _, rid, _ in jobs}), 'corrections, at the decision', sum(at for *_, at in jobs))
    if look:
        batches.close()
        return
    samples, began = [], time.time()
    try:
        for low in range(0, len(jobs), 32):
            for (key, rid, at), packet in zip(jobs[low:low + 32], batches.packets([key for key, *_ in jobs[low:low + 32]]), strict=True):
                sample = {k: v for k, v in packet['sample'].items() if k not in ('target_mask', 'goal_mask')}
                sample['images'] = torch.as_tensor(np.asarray(sample['images'])).to(torch.uint8)
                t, before = batches.snapshot.view.trajectory(recordings[rid]['trajectory']), None
                if sample['task'] == 'push':  # Does the window begin before the first stroke after the decision?
                    stroke = np.flatnonzero(np.asarray(t['tick_phase'])[entries[rid]['decision_tick']:] == 'push')
                    before = bool(not len(stroke) or t.observation_ticks[int(key.rsplit(':', 1)[1])] < entries[rid]['decision_tick'] + stroke[0])
                masks = {k: np.packbits(np.asarray(packet['sample'][k]).astype(bool)) for k in ('target_mask', 'goal_mask') if packet['sample'].get(k) is not None}  # Beside the sample: which pixels show the told piece, for a later mask loss; [240, 320] packed.
                samples.append(dict(before_stroke=before, masks=masks, sample=sample, id=rid, folder=recordings[rid]['trajectory'].split('/')[-1], pile=recordings[rid]['trajectory'].split('/')[0], at_decision=at))
    finally:
        batches.close()
    torch.save(samples, out + '.part')
    Path(out + '.part').replace(out)
    l.say('done', len(samples), round((time.time() - began) / max(1, len(samples)), 3), 's each', dict(Counter(x['sample']['task'] for x in samples)))


if __name__ == '__main__':
    main()
