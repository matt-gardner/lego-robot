"""One set of the recordings behind the turned and single windows of rl_mix.py, so that the lessons can render them live. Each source set was checked when it was built; here only what is used is taken over.
usage: turns_live.py build | check [COUNT]      build -> data/corrections/turns-live and mix-live/keys.json {number of the row: window}; check: renders some and compares them with the stored windows (uses the GPU)"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import pickle
import sys
import time

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np

C, DEST, POOL = ROOT / 'data/corrections', os.environ.get('TURNS_SET', 'turns-live'), W / os.environ.get('MIX_POOL', 'mix-live')  # A new pool is built beside the one in use: MIX_POOL and TURNS_SET together.
SETS = 'turns-new-1 turns-round5 turns-round6 turns-replace turns-round8 turns-round9 turns-replace-2 turns-round10 turns-round10b turns-replace-3 round-turn-turn-4 round-4-B-without-faulty'.split() + os.environ.get('MORE_SETS', '').split()
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def rows():
    pools, found = pickle.loads((POOL / 'rows.pkl').read_bytes())['pools'], {}
    for name in ('with_stay', 'only_turns', 'small'):
        found.update({r['number']: r for pair in pools[name] for side in pair for r in side})
    for name in ('closing', 'fast', 'early', 'near'):
        found.update({r['number']: r for r in pools[name]})
    found.update({r['number']: r for own in pools['middle'] for r in own})
    return found


def merged():
    from so101.sft_view import KIND, SCHEMA

    every = rows()
    wanted = {r['id'].split('/')[-1] for r in every.values()}
    report, taken = None, {}
    for name in SETS:
        store = C / name / 'sft'
        own = json.loads((store / 'revisions' / json.loads((store / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
        if report is None:
            report = dict(own, recordings={}, corrections={}, segments={}, jumping_windows={}, set_weights={}, prefix_audit={} if isinstance(own.get('prefix_audit'), dict) else own.get('prefix_audit'))
        assert own['normalization'] == report['normalization'] and own['made_for'] == report['made_for'], name
        new = {rid: row for rid, row in own['recordings'].items() if row['trajectory'].split('/')[1] in wanted and rid not in taken}
        taken.update(dict.fromkeys(new, name))
        names = {row['trajectory'] for row in new.values()}
        report['recordings'].update(new)
        for part in ('corrections', 'jumping_windows'):
            report[part].update({rid: value for rid, value in own[part].items() if rid in new})
        report['segments'].update({key: spec for key, spec in own['segments'].items() if spec['trajectory'] in names})
        say(name, len(new))
    report['train_segments'] = sorted(report['segments'])
    report['summary'] = dict(train_segments=len(report['segments']), validation_segments=0, recordings=len(report['recordings']), excluded={})
    barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
    wrong = {row['trajectory'].split('/')[0] for row in report['recordings'].values()} & barred
    assert not wrong, sorted(wrong)[:5]
    dest = C / DEST
    assert not dest.exists(), 'there already'
    for rid, row in report['recordings'].items():
        link = dest / 'trajectories' / row['trajectory']
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((C / taken[rid] / 'trajectories' / row['trajectory']).resolve(strict=True))
    body = (json.dumps(dict(report, schema=SCHEMA, kind=KIND), indent=1, sort_keys=True, allow_nan=False) + '\n').encode()
    revision = hashlib.sha256(body).hexdigest()
    folder = dest / 'sft/revisions' / revision
    folder.mkdir(parents=True)
    (folder / 'collection.json').write_bytes(body)
    (dest / 'sft/CURRENT.json').write_text(json.dumps(dict(revision=revision)))
    from so101.control_model.rolling_resident import Snapshot
    snapshot, windows = Snapshot(dest / 'sft'), {}
    for key, value in snapshot.data.items():
        rid = snapshot.segments[value[2]][0]['recording_id']
        windows[rid, int(key.rsplit(':', 1)[1])] = key
    of, keys, why = {row['trajectory'].split('/')[1]: rid for rid, row in report['recordings'].items()}, {}, Counter()
    for number, r in every.items():
        rid = of.get(r['id'].split('/')[-1])
        if rid is None:
            why['not in a set'] += 1
            continue
        if 'tick' in r:
            ticks = np.asarray(snapshot.view.trajectory(report['recordings'][rid]['trajectory']).observation_ticks)
            frame = int(np.searchsorted(ticks, r['tick']))
            if frame >= len(ticks) or ticks[frame] != r['tick']:
                why['not on a picture'] += 1
                continue
        else:
            frame = report['corrections'][rid]['decision_frame']
        if (rid, frame) in windows:
            keys[str(number)] = windows[rid, frame]
        why['found' if (rid, frame) in windows else 'no window there'] += 1
    (POOL / 'keys.json').write_text(json.dumps(keys))
    say('SET READY', DEST, len(report['recordings']), 'recordings |', dict(why))


def batches(statistics, workers=2):
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()

    def make(root):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask = True
        return found
    return CorrectionBatches(C / DEST / 'sft', make, seed=0, workers=workers, renderer={'samples': 256}, restart_bytes=float(os.environ.get('RENDERER_BYTES', 3.8e9)))


def check(count):
    statistics = json.loads((ROOT / 'outputs/turn-mix-7/training/averaged/metadata.json').read_text())['normalization']
    every, keys, pictures = rows(), json.loads((POOL / 'keys.json').read_text()), np.load(POOL / 'images.npy', mmap_mode='r')
    some = [int(n) for n in np.random.default_rng(3).permutation(sorted(keys, key=int))[:count]]
    live, off = batches(statistics), []
    try:
        began = time.time()
        packets = live.packets([keys[str(n)] for n in some])
        took = time.time() - began
        for n, packet in zip(some, packets):
            r, sample = every[n], packet['sample']
            image = np.asarray(sample['images'])
            off.append([np.abs(image.astype(int) - pictures[n].astype(int)).mean(), *(np.abs(np.asarray(sample[k], float) - np.asarray(r['sample'][k], float)).max() for k in ('history_state', 'history_action', 'entity_box', 'entity_visibility')), float('target_mask' in sample and np.asarray(sample['target_mask']).any()),
                        np.abs(np.asarray(sample['actions'], float) - r['trainer_actions']).max() if 'trainer_actions' in r else np.nan])
    finally:
        live.close()
    off = np.array(off)
    say(count, 'windows', round(took / count, 3), 's each | picture, mean difference of 255, middle and largest', np.median(off[:, 0]).round(3), off[:, 0].max().round(3), '| state, order, box, seen: largest', off[:, 1:5].max(0).round(5).tolist(), '| with a mask', off[:, 5].mean(), '| answers', np.nanmax(off[:, 6]).round(5))
    print(np.sort(off[:, 0])[-8:].round(2))


if __name__ == '__main__':
    merged() if sys.argv[1] == 'build' else check(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
