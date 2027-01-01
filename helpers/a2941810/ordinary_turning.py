"""Windows from ORDINARY grasp recordings in which the hand still lacks 5 to 20 degrees and doesn't close within half a second: at most two of a pile, as many piles as there are. Rows as turn_render.py makes them ('N turning'), for NEAR of fast_mix2.py. Barred piles never; those of every fifth pile are there to be asked, fast_mix2.py keeps them out of the teaching.
USES THE GPU (renderer).      usage: ordinary_turning.py OUT.pkl [WORKERS]      ordinary_turning.py look      (counts and chooses only, light, no GPU -> ordinary-turning.json)"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

import lie_probe as l

STORE = l.ROOT / 'data/sft-audited-20261226'


def choose():
    """``[(recording id, frame, tick)]``: which moments, from the recordings alone."""
    from so101.sft_view import SftView, current
    from so101.trajectory_data import load_trajectory
    revision = current(STORE)
    view = SftView(STORE / 'revisions' / revision)
    training = {view.report['segments'][k]['trajectory'] for k in view.report['train_segments']}
    barred, of_pile, rng = set(json.loads((l.W / 'barred-piles.json').read_text())['barred']), defaultdict(list), np.random.default_rng(15)
    for rid, row in sorted(view.report['recordings'].items()):
        pile = row['trajectory'].split('/')[0]
        if row['command'] == 'grasp' and row['trajectory'] in training and pile not in barred:
            of_pile[pile].append((rid, row['trajectory']))
    chosen, none = [], 0
    for pile, own in sorted(of_pile.items()):
        found = []
        for i in rng.permutation(len(own))[:6]:
            rid, name = own[i]
            t = load_trajectory(l.ROOT / 'data/trajectories' / name)
            shut = np.flatnonzero(np.asarray(t['tick_phase']) == 'close')
            if not len(shut):
                continue
            fits = []
            for frame in range(4, len(t.observation_ticks) - 51, 3):
                tick = int(t.observation_ticks[frame])
                if tick > shut[0] - 250:
                    break
                need = l.needed(t, tick)
                if need is not None and 5 < abs(np.degrees(need[1][-1, 4] - need[2][4])) <= 20:
                    fits.append((rid, name, frame, tick))
            if fits:  # Rather late ones: near the piece, where it is in view.
                found.append(fits[int(rng.integers(len(fits) // 2, len(fits)))])
            if len(found) == 2:
                break
        none += not found
        chosen += found
    return revision, chosen, len(of_pile), none


def main():
    if sys.argv[1] == 'look':
        revision, chosen, piles, none = choose()
        (l.W / 'ordinary-turning.json').write_text(json.dumps(dict(revision=revision, chosen=chosen)))
        print(len(chosen), 'windows on', len({c[1].split('/')[0] for c in chosen}), 'of', piles, 'piles with grasps; none found on', none)
        return
    from so101.control_model.dense_render_pool import DenseRenderPool
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.rolling_native_loader import DatasetBridge
    from so101.control_model.rolling_resident import Snapshot
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    from types import SimpleNamespace
    out, workers = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 6
    listed, renderer = json.loads((l.W / 'ordinary-turning.json').read_text()), {'samples': 256}
    statistics = json.loads((l.ROOT / 'outputs' / l.WINNER / 'metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=renderer)
    provider.seen = Errors()
    snapshot = Snapshot(STORE, revision=listed['revision'])
    dataset = EntityTrajectoryDataset(snapshot.root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors(), excluded_sources=tuple(snapshot.view.split['validation']))
    batches = object.__new__(CorrectionBatches)  # Only its rendering; it holds no corrections.
    batches.snapshot, batches.windows = snapshot, SimpleNamespace(state_of={})
    batches.index = {f"{dataset.episodes[episode][1]['recording_sha256']}:{frame}": i for i, ((episode, _), frame) in enumerate(zip(dataset.samples, dataset.first_frames, strict=True))}
    batches.pool, batches.workers, batches.count, batches.batches = DenseRenderPool(nslots=workers, catalog=snapshot.root, renderer=renderer, restart_bytes=None), workers, 0, 0
    batches.bridge = DatasetBridge(dataset, batches.pool)
    batches.bridge.catalog = str(snapshot.root)
    sha = {}
    for md, _ in snapshot.segments.values():
        sha[md['recording_id']] = md['recording_sha256']
    jobs, gone = [], 0
    for rid, name, frame, tick in listed['chosen']:
        key = next((k for d in (0, 1, -1, 2, -2) for k in [f'{sha.get(rid)}:{frame + d}'] if k in batches.index), None)  # The nearest frame that is a window of the collection.
        if key is None:
            gone += 1
            continue
        t = snapshot.view.trajectory(name)
        jobs.append((key, name, int(t.observation_ticks[int(key.rsplit(':', 1)[1])])))
    l.say(len(jobs), 'windows, without one in the collection', gone)
    rows, began = [], time.time()
    try:
        for low in range(0, len(jobs), 32):
            part = jobs[low:low + 32]
            for (key, name, tick), packet in zip(part, batches.packets([key for key, *_ in part]), strict=True):
                t, sample = snapshot.view.trajectory(name), packet['sample']
                need, wanted, applied = l.needed(t, tick)
                rows.append(dict(group='N turning', scene=f'ordinary {name}', pile=t.doc['pile_id'], id=t.folder.name, need=need, wanted=wanted, applied=applied, limits=t.joint_limits, tick=tick, trainer_actions=np.asarray(sample['actions'], np.float32), stay=False,
                                 sample=dict({k: np.asarray(sample[k]) for k in ('images', 'history_state', 'history_action', 'entity_mask', 'entity_box', 'entity_visibility')}, roles=list(sample['roles']))))
    finally:
        batches.pool.close()
    out.write_bytes(pickle.dumps(rows))
    l.say('done', len(rows), round((time.time() - began) / max(1, len(rows)), 3), 's each', dict(Counter(bool(r['sample']['entity_box'].any(0)[7]) for r in rows)), 'piece in view')


if __name__ == '__main__':
    main()
