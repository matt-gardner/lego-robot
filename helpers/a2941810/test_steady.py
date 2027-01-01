"""Tests of loop_steady.py, before plays run beside the lessons. The GPU for itself, a training server that nobody else uses.
usage: test_steady.py SERVER SET-OF-NEW-ANSWERS      environment as loop_c.sh sets it (WEIGHTS, HEAD, ENGINE_SHA256, RECORDINGS ...)
1. the second model gives the plans of the running mean;  2. a play does not depend on how long its plans take;  3. plays between two parts of a step leave the gradients as they are;  4. how fast, how much memory."""
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main():
    import torch
    import rollouts as r
    from loop_play import L, number
    from loop_steady import Steady
    from rl_sft import DATA, ROOT, MaskTraining, attach_mask_head, load_entity_checkpoint, open_encoder, say, trainer
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    from so101.rollout_policy import Episode, Known, Renders, play_steps
    from so101.trajectory_data import load_trajectory
    server, folder, out = ROOT / 'data/collection-logs/episode-tests' / sys.argv[1], Path('/tmp/a294-steady'), Path('/tmp/a294-steady/out')
    shutil.rmtree(folder, ignore_errors=True)
    out.mkdir(parents=True)
    (folder / 'tasks').symlink_to(L / 'tasks')
    weights, gb = os.environ['WEIGHTS'], lambda: round(torch.mps.driver_allocated_memory() / 1e9, 1)
    policy, config, normalization = loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.float().eval()
    policy.model.box_to_base = .78
    for p in policy.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {key: p for key, p in policy.named_parameters() if p.requires_grad}
    learns.update(open_encoder(policy, number('IMAGE_LAYERS', 4)))
    policy.model.rl_train_full_model = True
    attach_mask_head(policy, torch.load(ROOT / 'outputs' / os.environ['HEAD'], map_location='cpu', weights_only=True))
    MaskTraining(policy, 2e-4, None)
    policy.model.mask_to_base, policy.model.mask_to_images = number('MASK_TO_BASE', .5), number('MASK_TO_IMAGES', .25)
    torch.manual_seed(5)
    mean = {key: p.detach() * (1 + .003 * torch.randn_like(p)) for key, p in learns.items()}  # Clearly another model than the one that learns.
    before = gb()
    plays = Steady(loaded, learns, mean, out, server, os.environ['ENGINE_SHA256'], say, weights, folder=folder)
    say('second model: graphics GB before', before, 'after', gb())

    # 1.
    import pickle
    rows = pickle.loads((W / 'mine-mine-fresh-stand-1.pkl').read_bytes())[:16]
    ask = lambda who: who.decide([dict(x['sample']) for x in rows], list(range(16)))[0]
    from loop_play import Playing
    first, plain = ask(plays.policy), ask(Playing(loaded, sizes=(4, 8, 16)))
    kept = {key: p.detach().clone() for key, p in learns.items()}
    with torch.no_grad():
        for key, p in learns.items():
            p.copy_(mean[key])
    swapped = ask(Playing(loaded, sizes=(4, 8, 16)))
    with torch.no_grad():
        for key, p in learns.items():
            p.copy_(kept[key])
        some = next(iter(mean))
        mean[some].lerp_(kept[some], .5)
        follows = dict(plays.loaded[0].named_parameters())[some]
    same = follows.data.equal(mean[some])
    say('1. PLANS of the second model against the mean in the first: most apart', float(np.abs(first - swapped).max()), '| against the learning weights', float(np.abs(first - plain).max()), '| follows the mean', same)
    assert np.abs(first - swapped).max() < 1e-4 < np.abs(first - plain).max() and same

    # 2. Plans that depend on nothing but the play and the number of the decision, once at once and once with delays.
    until = time.time() + 240
    while time.time() < until and sum(v == 'ready' for v in plays.asked.values()) < 30:
        plays.tend()
        time.sleep(1)
    names = [name for name in plays.rows if plays.asked.get(name) == 'ready'][:4]
    say(sum(v == 'ready' for v in plays.asked.values()), 'starts ready')

    class Fixed(Playing):
        def decide(self, samples, seeds, noise_scale=0.):
            chunks = []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                chunks.append(np.cumsum(rng.normal(0, .03, (50, 6)), 0))
            return np.array(chunks, np.float32), None
    known = {name: Known(*(lambda t: (t.folder, t.joint_limits))(load_trajectory(plays.recordings / 'trajectories' / plays.rows[name]['trajectory']))) for name in names}
    renders, motions, ends = Renders(2, config, normalization, kept=6, errors=Errors()), [], []
    for late in (False, True):
        episodes = [Episode(f'test{int(late)}-{k}-{int(time.time())}', name, seed=11 + k, keep_motion=True) for k, name in enumerate(names)]
        steps, coin = play_steps(episodes, known, [(plays.client, dict(plays.info, slots=6))], Fixed(loaded), renders, 0., keep=False, most=16, share=.1, hold=0., silence=600.), random.Random(1)
        try:
            while True:
                next(steps)
                if late and coin.random() < .05:
                    time.sleep(coin.uniform(1, 4))
        except StopIteration:
            pass
        ends.append([(e.success, len(e.decisions)) for e in episodes])
        motions.append([dict(np.load(server / 'motion' / f'{e.name}.npz')) for e in episodes])
    renders.close()
    apart = [max(float(np.abs(a[key].astype(float) - b[key]).max()) if a[key].shape == b[key].shape else 9. for key in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz')) for a, b in zip(*motions)]
    say('2. SAME PLAYS at once and with delays of 1-4 s: most apart', apart, '| outcomes and decisions the same', ends[0] == ends[1], ends[0])
    assert max(apart) == 0 and ends[0] == ends[1]

    # 3.
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()

    def make(where):
        found = EntityTrajectoryDataset(where, 50, 4, 4, normalization=normalization, excluded_sources=(), wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.blind_grasps, found.untaught_moments, found.cut_pauses, found.open_table = True, {}, {}, True, .5
        return found
    own = CorrectionBatches(DATA / 'corrections' / sys.argv[2] / 'sft', make, workers=1, renderer={'samples': 256})
    batches = [own.batch(8) for _ in range(2)]
    own.close()

    def lesson(between):
        for p in learns.values():
            p.grad = None
        for k, batch in enumerate(batches):
            torch.manual_seed(k)
            torch.mps.manual_seed(k)
            np.random.seed(k)
            trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=4, accumulate_gradients=True, loss_scale=.5, depth=(.02, .8, 1., 1.))
            if between:
                between()
        return {key: p.grad.detach().clone() for key, p in learns.items() if p.grad is not None}

    def several():
        for _ in range(12):
            plays.pump()
            time.sleep(1)
    alone, again, beside = lesson(None), lesson(None), lesson(several)
    size = float(torch.sqrt(sum((g ** 2).sum() for g in alone.values())))
    off = lambda a, b: float(torch.sqrt(sum(((a[key] - b[key]) ** 2).sum() for key in a))) / size
    say('3. GRADIENTS: size', round(size, 3), '| run twice alone, apart', off(alone, again), '| with plays between, apart', off(alone, beside), '| batches decided', plays.decided, 'in flight', len(plays.flying))
    assert plays.decided and alone.keys() == beside.keys() and off(alone, beside) <= max(10 * off(alone, again), 1e-5)
    alone = again = beside = None

    # 4. Plays as fast as they go, nothing beside them: the ceiling.
    began, count, spent, done = time.time(), plays.decided, plays.spent, plays.count
    while time.time() - began < 150:
        plays.pump()
        plays.tend()
        time.sleep(.05)
    took = time.time() - began
    finished = len((folder / 'plays/attempts.jsonl').read_text().splitlines()) if (folder / 'plays/attempts.jsonl').exists() else 0
    say('4. PLAYS ALONE,', plays.slots, 'in flight:', round((plays.decided - count) / took, 2), 'batches a second, in the pump', round((plays.spent - spent) / took, 2), 'of the time | tasks begun', plays.count, 'finished', finished, '| graphics GB', gb(), '| failed', plays.failed)
    from so101.control_model.dense_render_memory import footprint
    say('   this process', round(footprint(os.getpid()) / 1e9, 1), 'GB, renderers of the plays', [round(footprint(p.pid) / 1e9, 1) for p in plays.renders.processes])
    plays.close()
    assert not plays.failed
    say('STEADY: ALL TESTS PASSED')


if __name__ == '__main__':
    main()
