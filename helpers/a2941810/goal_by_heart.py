"""Can the goal's direction be learned with the hand gone, from today's inputs, and how fast? A copy of the weights is taught ONLY the two-goal states (picture, arm and noise the same, only the goal differs); 25 states held back, and the push panel's hand-gone states on piles never taught. Nothing is saved but the scores (coordinator's question, Dec 30 18:36Z).
usage: goal_by_heart.py prepare                                renders (GPU, small; may run beside a training)
       goal_by_heart.py WEIGHTS OUT.jsonl                      STEPS=200 RATE=3e-5 STATES=16 (a step) EVERY=40 HELD=25 GB=24      alone on the GPU"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

import push_panel as p

W, ROOT, FILE = p.W, p.ROOT, p.W / 'goal-by-heart.pkl'
number = lambda key, usual: type(usual)(float(os.environ.get(key, usual)))


def prepare():
    import two_goal_panel
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    two_goal_panel.FILE = W / 'two-goal-panel-all.pkl'
    two_goal_panel.prepare(1000)
    statistics = json.loads((ROOT / 'outputs/night-2/weights-1006/metadata.json').read_text())['normalization']
    found = json.loads((W / 'pairs.json').read_text())
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()
    make = lambda root: EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
    live = CorrectionBatches(ROOT / 'data/corrections' / found['set'] / 'sft', make, seed=0, workers=1, renderer={'samples': 256})
    try:
        names = sorted(found['pairs'])
        packets = live.packets([key for name in names for key in found['pairs'][name][0][:2]])
    finally:
        live.close()
    FILE.write_bytes(pickle.dumps(dict(names=names, samples=[x['sample'] for x in packets])))
    p.say('BY HEART READY', len(names), 'states,', len(packets), 'windows')


def turned(sample):
    """The same window with the first two told rows exchanged: the trainer gives them in a new order each time."""
    out = dict(sample)
    for key, value in sample.items():
        if key == 'roles':
            out[key] = type(value)([value[1], value[0], *value[2:]])
        elif key.startswith('entity_') and np.ndim(value) and len(value) == 4:
            out[key] = value[[1, 0, 2, 3]]
        elif key.startswith('future_') and np.ndim(value) > 1 and value.shape[1] == 4:
            out[key] = value[:, [1, 0, 2, 3]]
    return out


def main(weights, out):
    import torch
    from torch.utils.data import default_collate
    import so101.train_entity_sim as trainer
    from rl_sft import open_encoder
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints

    torch.mps.set_per_process_memory_fraction(number('GB', 24.) * 1e9 / torch.mps.recommended_max_memory())
    torch.manual_seed(1)
    policy, config, norm = loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.float().eval()
    if number('DISTANCE', 0):  # Matt, Dec 30: the approximate distance piece - goal, see told_distance.py.
        from open_distance import open_distance
        config = open_distance(policy, config, norm)
        loaded = policy, config, norm
    policy.model.box_to_base = .78
    for q in policy.model.vlm_with_expert.get_vlm_model().parameters():
        q.requires_grad_(False)
    learns = {k: q for k, q in policy.named_parameters() if q.requires_grad}
    own = open_encoder(policy, 4)
    learns.update(own)
    policy.model.rl_train_full_model = True
    new = [q for k, q in learns.items() if 'told_distance_proj' in k]
    optimizer = torch.optim.AdamW([dict(params=[q for k, q in learns.items() if k not in own and 'told_distance_proj' not in k]), dict(params=list(own.values())), *([dict(params=new)] if new else [])], lr=0., weight_decay=1e-10)
    store, rng = pickle.loads(FILE.read_bytes()), np.random.default_rng(3)
    names, windows = store['names'], store['samples']
    order = np.random.default_rng(11).permutation(len(names))
    held, taught = set(order[:number('HELD', 25)].tolist()), order[number('HELD', 25):]
    asked = pickle.loads((W / 'two-goal-panel-all.pkl').read_bytes())
    assert [r['id'] for r in asked[::2]] == names
    panel = pickle.loads(p.FILE.read_bytes())
    gone = [r for r in panel if r['moment'] == 'gone']
    decide = BatchPolicy(loaded, sizes=(16,)).decide

    def reacts():
        """How far the plan moves when only the goal turns away from the piece, by 0, 2 and 5 degrees, on the states held back: cm, a state against itself."""
        rows, found = [r for i, r in enumerate(asked) if i // 2 in held and r['state'] == 'short'], {}
        for degrees in (0, 2, 5):
            changed = []
            for r in rows:
                sample = dict(r['sample'])
                box = np.array(sample['entity_box'], np.float32)
                goal, piece = box[0, :3], box[1, :3] / np.linalg.norm(box[1, :3])
                aside = goal - (goal @ piece) * piece
                box[0, :3] = np.cos(np.radians(degrees)) * piece + np.sin(np.radians(degrees)) * aside / np.linalg.norm(aside)
                sample['entity_box'] = torch.as_tensor(box) if isinstance(sample['entity_box'], torch.Tensor) else box
                changed.append(dict(r, sample=sample))
            found[degrees] = moved_by(changed).mean(1)
        return {f'{d} degrees, cm nearer': round(100 * float(np.median(found[0] - found[d])), 1) for d in (2, 5)}

    def farther():
        """How far the plan moves when the told distance alone is 10 mm more or less, on the states held back: cm nearer to the piece than with the true one."""
        from so101.control_model import told_distance
        rows, real, found = [r for i, r in enumerate(asked) if i // 2 in held], told_distance.distance, {}
        try:
            for mm in (0, 10, -10):
                told_distance.distance = lambda *a, mm=mm: (lambda far, known: ((far + mm).clamp(min=0) * known, known))(*real(*a))
                found[mm] = moved_by(rows).mean(1)
        finally:
            told_distance.distance = real
        short = np.array([r['state'] == 'short' for r in rows])
        return {'short, told 10 mm less': round(100 * float(np.median((found[0] - found[-10])[short])), 1), 'done, told 10 mm more': round(100 * float(np.median((found[0] - found[10])[~short])), 1)}

    def at_piece():
        """The hand still at the piece: leaves when done, stays when short."""
        rows = [r for r in panel if r['moment'] == 'at the piece']
        moves, short = moved_by(rows), np.array([r['state'] == 'short' for r in rows])
        leaves = {name: round(float((moves[which] > p.MOVED).mean()), 3) for name, which in (('done_leaves', ~short), ('short_leaves', short))}
        return dict(leaves, gap=round(leaves['done_leaves'] - leaves['short_leaves'], 3))

    def moved_by(rows):
        moves = []
        for low in range(0, len(rows), 16):
            some, both = rows[low:low + 16], []
            for d in range(2):
                chunks = decide([dict(r['sample']) for r in some], [int(hashlib.sha256(f"{r['id']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]
                both.append([np.linalg.norm(p.hand(decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(norm['action_std']) + np.asarray(norm['action_mean'])).astype(np.float32), norm), r['limits'])[-1]) - r['piece']) - r['now'] for r, c in zip(some, chunks)])
            moves += list(zip(*both))
        return np.array(moves)

    def back(rows):
        moves = moved_by(rows)
        short, done = (moves[[r['state'] == s for r in rows]] for s in ('short', 'done'))
        return dict(short=round(float((short < -p.MOVED).mean()), 3), done=round(float((done < -p.MOVED).mean()), 3), gap=round(float((short < -p.MOVED).mean() - (done < -p.MOVED).mean()), 3), apart_cm=round(100 * float(np.median(done.mean(1)) - np.median(short.mean(1))), 1))

    def scores():
        with torch.no_grad():
            found = dict(taught=back([r for i, r in enumerate(asked) if i // 2 not in held]), held_back=back([r for i, r in enumerate(asked) if i // 2 in held]), push_panel=back(gone), push_panel_at_piece=at_piece(), goal_turned=reacts(), **(dict(distance_moved=farther(), new_weights=round(float(new[0].detach().std()), 4)) if new else {}))
        torch.mps.empty_cache()
        return found

    began, queue, losses, gaps, until, rate = time.time(), [], [], {}, number('STEPS', 200), number('RATE', 3e-5)
    step = -1
    while (step := step + 1) <= until:
        if step % number('EVERY', 50) == 0:
            row = dict(step=step, rate=rate, times_each=round(step * number('STATES', 16) / len(taught), 1), action_loss=round(float(np.mean(losses)), 4) if losses else None, **scores(), minutes=round((time.time() - began) / 60, 1), graphics_gb=round(torch.mps.driver_allocated_memory() / 1e9, 1))
            losses, gaps[step] = [], row['taught']['gap']
            p.say(json.dumps(row))
            with open(out, 'a') as f:
                f.write(json.dumps(dict(row, weights=weights)) + '\n')
            if step == 200 == until and gaps[200] < .5:  # Coordinator, 20:50Z: rising = on to 400; flat = 100 steps at 1e-4, so that a low rate isn't taken for a weak input.
                rising = gaps[200] - gaps[100] >= .05
                until, rate = (400, rate) if rising else (300, 1e-4)
                p.say('goes on to', until, 'at', rate, 'rising' if rising else 'flat')
        if step == until or (W / 'THERMAL-STOP').exists():
            break
        while len(queue) < number('STATES', 16):
            queue += rng.permutation(taught).tolist()
        some, queue = queue[:number('STATES', 16)], queue[number('STATES', 16):]
        chosen = [turned(windows[2 * i + side]) if rng.random() < .5 else windows[2 * i + side] for i in some for side in (0, 1)]
        batch = default_collate(chosen)
        batch['images'] = batch['images'].float().div_(255)
        batch['noise_of'] = torch.tensor([2 * (n // 2) for n in range(len(chosen))])  # One noise a state.
        for group, own_rate in zip(optimizer.param_groups, (rate, .1 * rate, number('NEW_RATE', 1e-3))):
            group['lr'] = own_rate * min(1., (step + 1) / 10)
        optimizer.zero_grad(set_to_none=True)
        found = trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, accumulate_gradients=True, loss_scale=1., depth=(.02, .8))[0]
        torch.nn.utils.clip_grad_norm_(list(learns.values()), 10.)
        optimizer.step()
        losses.append(float(found['action_loss']))


if __name__ == '__main__':
    prepare() if sys.argv[1] == 'prepare' else main(sys.argv[1], sys.argv[2])
