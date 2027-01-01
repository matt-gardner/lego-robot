"""TOLD_PLACES: grasp windows told as places. The picture, the states and the taught steps up to the lift must stay; piece as before, goal added; later windows of the same recording must be grasps again.
Uses the renderer for some seconds. usage: test_told_place.py goals round-rlN  -> place-goals.json | check round-rlN"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])


def goals(name):
    from so101.control_model.rolling_resident import Snapshot
    s = Snapshot(ROOT / f'data/corrections/{name}/sft')
    places = sorted(r['trajectory'] for r in s.view.report['recordings'].values() if r['command'] == 'place')
    found = {tuple(np.round(s.view.trajectory(places[i]).command['goal_xy'], 4).tolist()) for i in np.random.default_rng(5).permutation(len(places))[:900]}
    (W / 'place-goals.json').write_text(json.dumps(sorted(found)))
    g = np.array(sorted(found))
    print('GOALS', len(g), 'distance from the robot, m, 5/50/95%', np.percentile(np.hypot(*g.T), [5, 50, 95]).round(3).tolist())


def check(name):
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    statistics = json.loads((ROOT / 'outputs/night-3/weights-3280-mean/metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen, made = Errors(), []

    def make(root):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.cut_pauses, found.told_places = True, True, json.loads((W / 'place-goals.json').read_text())
        made.append(found)
        return found
    batches = CorrectionBatches(ROOT / f'data/corrections/{name}/sft', make, seed=0, workers=2, renderer={'samples': 256})
    submit = batches.bridge.submit
    batches.bridge.submit = lambda slot, count, index, pile, seed, **more: submit(slot, count, index, pile, index, **more)  # The same order of piece and goal each time.
    s, rng = batches.snapshot, np.random.default_rng(4)
    try:
        every = sorted(s.data)
        grasps = [k for k in rng.permutation(every)[:4000] if s.data[k][1] == 'grasp'][:60]
        places = [k for k in rng.permutation(every)[:4000] if s.data[k][1] == 'place'][:6]
        keys, got = [str(k) for k in grasps + places], []
        for share in (0., 1., 0.):
            made[0].told_place_share, batches.batches = share, 0
            got.append(batches.packets(keys))
        tally, dots = Counter(), []
        for a, b, c in zip(*got):
            a, b, c = a['sample'], b['sample'], c['sample']
            assert a.keys() == b.keys()
            for k, v in a.items():
                if k == 'images':  # Two renderings of one moment differ in single dots.
                    off = [float((x[k].float() - v.float()).abs().mean()) for x in (b, c)]
                    assert max(off) < .6, ('picture', off)
                    dots.append(off)
                    continue
                assert torch.equal(v, c[k]) if isinstance(v, torch.Tensor) else v == c[k], ('not as before afterwards', k)
                assert not isinstance(v, torch.Tensor) or v.shape == b[k].shape and v.dtype == b[k].dtype, k
            tally[a['task'], b['task']] += 1
            if a['task'] == b['task']:
                assert all(torch.equal(v, b[k]) if isinstance(v, torch.Tensor) else v == b[k] for k, v in a.items() if k != 'images')
                continue
            for k in ('history_state', 'history_action', 'actions', 'target_mask'):
                assert torch.equal(a[k], b[k]), k
            assert (b['action_is_pad'] | ~a['action_is_pad']).all() and not b['action_is_pad'][0]
            tally['steps left out from the lift on'] += int((b['action_is_pad'] & ~a['action_is_pad']).sum())
            assert int(a['entity_mask'].sum()) == 1 and int(b['entity_mask'].sum()) == 2 and bool(b['has_goal']) and not bool(a['has_goal'])
            piece = b['roles'].index(a['roles'][0])
            assert torch.allclose(a['entity_box'][0], b['entity_box'][piece]) and torch.allclose(a['future_box'][:, 0], b['future_box'][:, piece])
            goal = 1 - piece
            assert float(b['entity_box'][goal].abs().sum()) > 0 and b['roles'][goal] != a['roles'][0]
            tally['goal in the picture'] += bool(b['goal_mask'].any())
        real = [x['sample'] for x in got[0] if x['sample']['task'] == 'place'][0]
        told = next(x['sample'] for x in got[1] if x['sample']['task'] == 'place')
        assert set(real['roles']) == set(told['roles'])
        print('TOLD PLACE OK', dict(tally), 'picture, mean difference of 255 as place / as grasp again, largest', np.max(dots, 0).round(3))
    finally:
        batches.close()


if __name__ == '__main__':
    dict(goals=goals, check=check)[sys.argv[1]](sys.argv[2])
