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
    if 'mid' in extra or 'early' in extra:  # Other pictures of the same scenes, no new planning. mid: 0.2 s after the decision until 0.8 s before the jaws close, up to three windows a recording (the hand is turned by then in more than 80%: they teach staying). early: the first third of a second after the decision, with most of the turn still ahead.
        low, high = (17, 170) if 'early' in extra else (100, 10 ** 9)
        rng, frames = np.random.default_rng(12), {}
        for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
            rid = batches.snapshot.segments[segment][0]['recording_id']
            if entries[rid].get('newest') == 'turn-scenes':
                frames.setdefault(rid, []).append((int(key.rsplit(':', 1)[1]), key))
        jobs = []
        for rid, own in sorted(frames.items()):
            t, first = view.trajectory(view.report['recordings'][rid]['trajectory']), entries[rid]['decision_tick']
            shut = np.flatnonzero(np.asarray(t['tick_phase'])[first:] == 'close')
            if len(shut):
                fits = [(key, int(t.observation_ticks[frame])) for frame, key in sorted(own) if first + low <= t.observation_ticks[frame] <= first + min(high, shut[0] - 400)]
                for part in np.array_split(np.arange(len(fits)), min(3, len(fits))) if fits else ():
                    key, tick = fits[rng.choice(part)]
                    jobs.append((key, rid))
                    ticks[key] = tick
        jobs = [jobs[i] for i in rng.permutation(len(jobs))][:int(extra.split('=')[1]) if '=' in extra else None]
    if 'shut' in extra:  # Around the beginning of the closing, 0.2 s before to 0.5 s after it, up to three windows a recording: the rows that are carried out do close the jaws.
        rng, frames = np.random.default_rng(13), {}
        for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
            rid = batches.snapshot.segments[segment][0]['recording_id']
            if entries[rid].get('newest') == 'turn-scenes':
                frames.setdefault(rid, []).append((int(key.rsplit(':', 1)[1]), key))
        jobs = []
        for rid, own in sorted(frames.items()):
            t, first = view.trajectory(view.report['recordings'][rid]['trajectory']), entries[rid]['decision_tick']
            shut = np.flatnonzero(np.asarray(t['tick_phase'])[first:] == 'close')
            if len(shut):
                fits = [(key, int(t.observation_ticks[frame])) for frame, key in sorted(own) if frame >= entries[rid]['decision_frame'] and first + shut[0] - 100 <= t.observation_ticks[frame] <= first + shut[0] + 250]
                for part in np.array_split(np.arange(len(fits)), min(3, len(fits))) if fits else ():
                    key, tick = fits[rng.choice(part)]
                    jobs.append((key, rid))
                    ticks[key] = tick
        jobs = [jobs[i] for i in rng.permutation(len(jobs))][:int(extra.split('=')[1]) if '=' in extra else None]
    if 'turning' in extra:  # The hand still lacks 5 to 20 degrees and the jaws do not close within half a second: up to three windows a recording, as far apart in time as they come. Such answers are rare in the other modes.
        rng, frames = np.random.default_rng(14), {}
        for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
            rid = batches.snapshot.segments[segment][0]['recording_id']
            if entries[rid].get('newest') == 'turn-scenes':
                frames.setdefault(rid, []).append((int(key.rsplit(':', 1)[1]), key))
        jobs = []
        for rid, own in sorted(frames.items()):
            t, first = view.trajectory(view.report['recordings'][rid]['trajectory']), entries[rid]['decision_tick']
            shut = np.flatnonzero(np.asarray(t['tick_phase'])[first:] == 'close')
            if not len(shut):
                continue
            fits = []
            for frame, key in sorted(own):
                tick = int(t.observation_ticks[frame])
                if first < tick <= first + shut[0] - 250:
                    found = l.needed(t, tick)
                    if found is not None and 5 < abs(np.degrees(found[1][-1, 4] - found[2][4])) <= 20:
                        fits.append((key, tick))
            for part in np.array_split(np.arange(len(fits)), min(3, len(fits))) if fits else ():
                key, tick = fits[rng.choice(part)]
                jobs.append((key, rid))
                ticks[key] = tick
        jobs = [jobs[i] for i in rng.permutation(len(jobs))][:int(extra.split('=')[1]) if '=' in extra else None]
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
                rows.append(dict(group='N near' if 'near' in extra else 'N mid' if 'mid' in extra else 'N early' if 'early' in extra else 'N shut' if 'shut' in extra else 'N turning' if 'turning' in extra else 'M turned', scene=f"{name} {entries[rid]['turned']}", pile=t.doc['pile_id'], id=t.folder.name, need=None if found is None else found[0], wanted=None if found is None else found[1], applied=None if found is None else found[2],
                                 limits=t.joint_limits, tick=int(ticks[key]), trainer_actions=np.asarray(sample['actions'], np.float32), stay=bool(entries[rid].get('stay')), sample=dict({k: np.asarray(sample[k]) for k in ('images', 'history_state', 'history_action', 'entity_mask', 'entity_box', 'entity_visibility')}, roles=list(sample['roles']))))
    finally:
        batches.close()
    out.write_bytes(pickle.dumps(rows))
    l.say('done', len(rows), round((time.time() - began) / max(1, len(rows)), 3), 's each')


if __name__ == '__main__':
    main()
