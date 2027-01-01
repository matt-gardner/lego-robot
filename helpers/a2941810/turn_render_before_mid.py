"""The answers of new turned scenes at their decision, rendered as the training does, as rows for fast_mix.py (MORE_TURNS). USES THE GPU (the renderer draws through Metal).
usage: turn_render.py SET OUT.pkl [WORKERS] [near=MOST|look]       near: instead one window a recording from shortly before its jaws close (0.2 to 0.8 s), the hand by then nearly right or still turning: rows of their own, no scenes. look: only counts, no GPU."""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import lie_probe as l


def main():
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    import json
    name, out, workers = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4
    statistics = json.loads((l.ROOT / 'outputs' / l.WINNER / 'metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()
    make = lambda root: EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
    batches = CorrectionBatches(l.ROOT / f'data/corrections/{name}/sft', make, seed=0, workers=workers, renderer={'samples': 256})
    view = batches.snapshot.view
    entries, jobs = view.report['corrections'], []
    for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
        rid = batches.snapshot.segments[segment][0]['recording_id']
        if entries[rid].get('newest') == 'turn-scenes' and int(key.rsplit(':', 1)[1]) == entries[rid]['decision_frame']:
            jobs.append((key, rid))
    extra = sys.argv[4] if len(sys.argv) > 4 else ''
    ticks = {key: entries[rid]['decision_tick'] for key, rid in jobs}
    if 'near' in extra:
        rng, frames = np.random.default_rng(11), {}
        for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
            rid = batches.snapshot.segments[segment][0]['recording_id']
            if entries[rid].get('newest') == 'turn-scenes':
                frames.setdefault(rid, []).append((int(key.rsplit(':', 1)[1]), key))
        jobs = []
        for rid, own in sorted(frames.items()):
            t = view.trajectory(view.report['recordings'][rid]['trajectory'])
            shut = np.flatnonzero(np.asarray(t['tick_phase'])[entries[rid]['decision_tick']:] == 'close')
            if len(shut):
                shut = (entries[rid]['decision_tick'] + shut[0]) * .002
                fits = [(key, int(t.observation_ticks[frame])) for frame, key in own if frame > entries[rid]['decision_frame'] and .2 <= shut - t.observation_ticks[frame] * .002 <= .8]
                if fits:
                    key, tick = fits[rng.integers(len(fits))]
                    jobs.append((key, rid))
                    ticks[key] = tick
        jobs = [jobs[i] for i in rng.permutation(len(jobs))][:int(extra.split('=')[1]) if '=' in extra else None]
    l.say(len(jobs), 'windows of', len({entries[rid]['turned'] for _, rid in jobs}), 'scenes')
    if 'look' in extra:  # Only how many there are.
        need = np.array([l.needed(view.trajectory(view.report['recordings'][rid]['trajectory']), ticks[key])[0] for key, rid in jobs[:400]])
        l.say('roll still needed until it closes, degrees (10/50/90%)', np.percentile(abs(need), (10, 50, 90)).round(1).tolist(), '| at most 8:', round(float((abs(need) <= 8).mean()), 2))
        batches.close()
        return
    rows, began = [], time.time()
    try:
        for low in range(0, len(jobs), 32):
            part = jobs[low:low + 32]
            for (key, rid), packet in zip(part, batches.packets([key for key, _ in part]), strict=True):
                t = view.trajectory(view.report['recordings'][rid]['trajectory'])
                found, sample = l.needed(t, ticks[key]), packet['sample']
                rows.append(dict(group='N near' if 'near' in extra else 'M turned', scene=f"{name} {entries[rid]['turned']}", pile=t.doc['pile_id'], id=t.folder.name, need=None if found is None else found[0], wanted=None if found is None else found[1], applied=None if found is None else found[2],
                                 limits=t.joint_limits, stay=bool(entries[rid].get('stay')), sample=dict({k: np.asarray(sample[k]) for k in ('images', 'history_state', 'history_action', 'entity_mask', 'entity_box', 'entity_visibility')}, roles=list(sample['roles']))))
    finally:
        batches.close()
    out.write_bytes(pickle.dumps(rows))
    l.say('done', len(rows), round((time.time() - began) / max(1, len(rows)), 3), 's each')


if __name__ == '__main__':
    main()
