"""More scenes for learn_lie.py: the audited stay-and-turn scenes of round-turn-turn-4, rendered as the training renders them, with the winner's picture features. GPU.
usage: lie_more.py [MOST]      -> lie-probe-more.pkl (rows as in lie-probe.pkl, group 'M turned'), lie-probe/more-after.npy"""
from collections import Counter, defaultdict
import pickle
import sys
import time

import numpy as np

import lie_probe as l


def main():
    import torch
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    most = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
    loaded = l.model_of(l.WINNER, 'mps')
    policy, config, statistics = loaded
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()
    make = lambda root: EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
    batches = CorrectionBatches(l.ROOT / 'data/corrections/round-turn-turn-4/sft', make, seed=0, workers=2, renderer={'samples': 256})
    view = batches.snapshot.view
    entries, jobs = view.report['corrections'], []
    for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
        rid = batches.snapshot.segments[segment][0]['recording_id']
        if entries[rid].get('newest') == 'turn-scenes' and int(key.rsplit(':', 1)[1]) == entries[rid]['decision_frame']:
            jobs.append((key, rid))
    by = defaultdict(list)
    for job in jobs:
        by[entries[job[1]]['turned']].append(job)
    jobs = [job for k in np.random.default_rng(8).permutation(len(by)) for job in by[sorted(by)[k]]][:most]  # Whole scenes in random order.
    l.say(len(jobs), 'answers of', len(by), 'scenes')
    rows, features, began = [], [], time.time()
    try:
        for low in range(0, len(jobs), 32):
            part = jobs[low:low + 32]
            some = []
            for (key, rid), packet in zip(part, batches.packets([key for key, _ in part]), strict=True):
                t = view.trajectory(view.report['recordings'][rid]['trajectory'])
                found, sample = l.needed(t, entries[rid]['decision_tick']), packet['sample']
                some.append(dict(group='M turned', scene=f"M {entries[rid]['turned']}", pile=t.doc['pile_id'], id=t.folder.name, need=None if found is None else found[0], wanted=None if found is None else found[1], applied=None if found is None else found[2], stay=entries[rid]['stay'], limits=np.asarray(t.joint_limits),
                                 sample=dict({k: np.asarray(sample[k]) for k in ('images', 'history_state', 'history_action', 'entity_mask', 'entity_box', 'entity_visibility')}, roles=list(sample['roles']))))
            with torch.no_grad():
                features.append(policy.model.vlm_with_expert.embed_image(l.observation(loaded, some, 'mps')[0][0]).float().cpu().numpy().astype(np.float16))
            rows += some
            if low // 32 % 10 == 0:
                l.say(low + len(part), round((time.time() - began) / (low + len(part)), 3), 's each')
    finally:
        batches.close()
    (l.W / 'lie-probe-more.pkl').write_bytes(pickle.dumps(rows))
    np.save(l.OUT / 'more-after.npy', np.concatenate(features))
    l.say('done', len(rows), Counter(r['stay'] for r in rows), 'without a closing', sum(r['need'] is None for r in rows), '| in view', sum(bool(r['sample']['entity_box'].any(0)[7]) for r in rows))


if __name__ == '__main__':
    main()
