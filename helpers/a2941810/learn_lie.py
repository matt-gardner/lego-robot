"""Can the winner learn to turn the hand to the piece's lie as the picture shows it, for piles it hasn't seen, and at which rate (test of learnability; no weights are kept)?
Trains on the pictures of lie-probe.pkl: the 1,800 turned-piece answers, 80% of their piles; every step takes whole scenes, so that only the lie differs, with one noise a scene. Scored on the other 20% and on the validation piles.
usage: learn_lie.py OUT.jsonl NAME=RATE[,images] ...       images: the picture part's last four layers learn too, at a third of the rate. Environment: STEPS EVERY SCENES MICRO START DEV
Stops at lie_stop, THERMAL-STOP or UNTIL (HH:MM UTC)."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

import lie_probe as l
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.simulation_dataset import TASK_PROMPTS
from so101.train_entity_sim import supervised_batch_losses
from so101.trajectory_data import decode_actions, decode_joints, encode_actions, encode_joints

number = lambda name, usual: type(usual)(os.environ.get(name, usual))
STEPS, EVERY, SCENES, MICRO, DEV, START, UNTIL = number('STEPS', 800), number('EVERY', 100), number('SCENES', 8), number('MICRO', 8), number('DEV', 'mps'), number('START', l.WINNER), number('UNTIL', '')
if DEV == 'mps':
    torch.mps.set_per_process_memory_fraction(number('GB', 40) * 1e9 / torch.mps.recommended_max_memory())
CACHE, KEEP, HARD = os.environ.get('CACHE') == '1', os.environ.get('KEEP'), os.environ.get('HARD') == '1'
if HARD:
    from so101 import train_entity_sim as trainer
    taught_as_usual = trainer.taught_joints

    def heavier(batch, valid):
        taught = taught_as_usual(batch, valid).float()
        before = torch.arange(taught.shape[1], device=taught.device)[None] <= batch['close_row'].to(taught.device)[:, None]
        taught[..., l.ROLL] *= 1 + 4 * before
        return taught
    trainer.taught_joints = heavier
out, pickle_rows = Path(sys.argv[1]), pickle.loads(l.FILE.read_bytes())
MORE = os.environ.get('MORE') == '1'  # The scenes of lie_more.py beside the others: taught ones only.
first_rows = len(pickle_rows)
if MORE:
    pickle_rows += pickle.loads((l.W / 'lie-probe-more.pkl').read_bytes())
rows = [r for r in pickle_rows if 'turned' in r['group'] and r['need'] is not None and r['sample']['entity_box'].any(0)[7]]
stop = lambda: (l.W / 'lie_stop').exists() or (l.W / 'THERMAL-STOP').exists() or bool(UNTIL) and time.strftime('%H:%M', time.gmtime()) >= UNTIL
held = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0  # As in lie_probe's reader.
by = defaultdict(list)
for i, r in enumerate(rows):
    by[r['group'], r['scene']].append(i)
scenes = {'learned': sorted(k for k, v in by.items() if k[0] == 'U turned' and not held(rows[v[0]]['pile']) and len(v) > 1), 'unseen': sorted(k for k, v in by.items() if k[0] == 'U turned' and held(rows[v[0]]['pile']) and len(v) > 1), 'validation': sorted(k for k, v in by.items() if k[0] == 'V turned' and len(v) > 1)}
print({k: (len(v), 'scenes', sum(len(by[s]) for s in v), 'answers') for k, v in scenes.items()}, flush=True)
if MORE:
    tested = {rows[i]['pile'] for k in ('unseen', 'validation') for s in scenes[k] for i in by[s]}
    extra = sorted(k for k, v in by.items() if k[0] == 'M turned' and len(v) > 1 and rows[v[0]]['pile'] not in tested and not held(rows[v[0]]['pile']))
    print('and', len(extra), 'more scenes to learn from,', sum(len(by[s]) for s in extra), 'answers', flush=True)
tests = {k: [i for s in (np.array(range(len(v)))[np.random.default_rng(4).permutation(len(v))[:number('SCORED', 45)]]) for i in by[v[s]]] for k, v in scenes.items()}
if MORE:  # After the choice of the tests, so that they are the same scenes as without.
    scenes['learned'] += extra
seed = lambda i, d: int(hashlib.sha256(f"{rows[i]['pile']}/{rows[i]['scene']}/{d}".encode()).hexdigest()[:7], 16)


def sample(r, statistics):
    last = encode_joints(r['applied'], r['limits']).astype(np.float32)
    shut = np.flatnonzero(r['wanted'][:, l.JAW] < l.CLOSED)
    return dict(r['sample'], close_row=int(shut[0]) if len(shut) else 50, images=torch.from_numpy(np.asarray(r['sample']['images'])), actions=encode_actions(encode_joints(r['wanted'], r['limits']).astype(np.float32), last, statistics).astype(np.float32), action_is_pad=np.zeros(50, bool),
                entity_box_valid=np.zeros(4, bool), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool), entity_camera_position=np.zeros((4, 3), np.float32), future_box=np.zeros((50, 4, 8), np.float32), future_box_known=np.zeros((50, 4), np.float32),
                **{f'future_{k}': np.zeros((50, 4), np.float32) for k in ('visibility', 'depth_m')}, **{f'future_{k}': np.zeros((50, 4), bool) for k in ('depth_valid', 'center_valid', 'shape_valid')}, task=TASK_PROMPTS['grasp'])


def score(loaded):
    loaded[0].eval()
    found = {}
    for name, own in tests.items():
        turn = {}
        for low in range(0, len(own), 16):
            some = own[low:low + 16]
            chunks = l.ways(loaded, [rows[i] for i in some], np.array([[seed(i, d) for d in range(2)] for i in some]), DEV)
            for k, i in enumerate(some):
                turn[i] = np.mean([l.turn_of(decode_joints(decode_actions(c, encode_joints(rows[i]['applied'], rows[i]['limits']).astype(np.float32), loaded[2]), rows[i]['limits']), rows[i]['applied']) for c in chunks[:, k]])
        need = {i: rows[i]['need'] for i in own}
        ideal = {i: l.turn_of(rows[i]['wanted'], rows[i]['applied']) for i in own}
        groups = defaultdict(list)
        for i in own:
            groups[rows[i]['scene']].append(i)
        pairs = [l.between(turn[a], turn[b]) / l.between(ideal[a], ideal[b]) for some in groups.values() for x, a in enumerate(some) for b in some[x + 1:] if 10 <= abs(l.between(ideal[a], ideal[b])) <= 75]
        big = [i for i in own if abs(need[i]) >= 10]
        found[name] = dict(slope=round(float(sum(turn[i] * need[i] for i in big) / sum(need[i] ** 2 for i in big)), 3), right=round(float(np.mean([np.sign(turn[i]) == np.sign(need[i]) for i in big])), 2), follows=round(float(np.median(pairs)), 3), pairs=len(pairs))
    loaded[0].train()
    return found


def reach(loaded, grey):
    """How much the whole plan changes with the picture, as lie_reach.py, one noise: the largest joint change within 1.5 s, middle over the states."""
    loaded[0].eval()
    found = {}
    for name in ('learned', 'unseen', 'validation'):
        groups = defaultdict(list)
        for i in tests[name]:
            groups[rows[i]['scene']].append(i)
        pairs = [max(((abs(l.between(rows[a]['need'], rows[b]['need'])), a, b) for a in some for b in some if a < b))[1:] for some in groups.values() if len(some) > 1][:40]
        a, b = [rows[x] for x, _ in pairs], [rows[y] for _, y in pairs]

        def plan(some):
            out = []
            for low in range(0, len(some), 16):
                part = some[low:low + 16]
                out += [decode_joints(decode_actions(c, encode_joints(r['applied'], r['limits']).astype(np.float32), loaded[2]), r['limits']) for c, r in zip(l.ways(loaded, part, np.full((len(part), 1), 77), DEV)[0], part)]
            return np.array(out)
        swap = lambda some, pictures: [dict(r, sample=dict(r['sample'], images=p)) for r, p in zip(some, pictures)]
        own, half = plan(a), len(a) // 2
        change = lambda one, two: round(float(np.median(np.degrees(np.abs(one - two))[:, :45, :5].max((1, 2)))), 1)
        found[name] = dict(states=len(a), planner_other_lie=change(np.array([r['wanted'] for r in a]), np.array([r['wanted'] for r in b])), other_lie=change(own, plan(b)), only_its_picture=change(own, plan(swap(a, [r['sample']['images'] for r in b]))),
                           other_pile=change(own, plan(swap(a, [a[(i + half) % len(a)]['sample']['images'] for i in range(len(a))]))), grey=change(own, plan(swap(a, [grey] * len(a)))))
    loaded[0].train()
    return found


for job in sys.argv[2:]:
    name, setting = job.split('=')
    rate, images = float(setting.split(',')[0]), 'images' in setting
    loaded = load_entity_checkpoint(l.ROOT / 'outputs' / START, DEV)
    policy, config, statistics = loaded
    policy.float().train()
    policy.model.box_to_base = .78
    for p in policy.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    few, path = [], []
    if 'path' in setting:  # What the action part makes of the pictures' keys and values, and its questions to them: five times the rate.
        path = [p for k, layer in enumerate(policy.model.vlm_with_expert.lm_expert.layers) if k % 2 for part in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj) for p in part.parameters()]
    main = [p for p in policy.parameters() if p.requires_grad and all(p is not q for q in path)]
    if CACHE:  # The picture part stands still, so its answers are taken from lie_probe's `pictures` (the winner's). The number of a picture travels as its colour.
        assert not images and START == l.WINNER
        order_of = {int(i): k for k, i in enumerate(np.load(l.OUT / 'winner-index.npy'))}
        known = torch.from_numpy(np.load(l.OUT / 'winner-after.npy').astype(np.float32)).to(DEV)
        if MORE:
            order_of.update({first_rows + j: len(known) + j for j in range(len(pickle_rows) - first_rows)})
            known = torch.cat((known, torch.from_numpy(np.load(l.OUT / 'more-after.npy').astype(np.float32)).to(DEV)))
        colour = lambda k: np.broadcast_to(np.array([k // 64 % 64 * 4 + 2, k % 64 * 4 + 2, k // 4096 * 4 + 2], np.uint8)[None, :, None, None], np.shape(rows[0]['sample']['images'])).copy()
        whole, expert = {id(r): i for i, r in enumerate(pickle_rows)}, policy.model.vlm_with_expert
        real = expert.embed_image
        for r in rows:
            k = order_of[whole[id(r)]]
            r['picture'] = r['sample']['images']
            r['sample'] = dict(r['sample'], images=colour(k))
        part_of = lambda image, c: (((image[:, c, 400, 256] + 1) * 127.5 - 2) / 4).round().long()
        cached = lambda image: known[part_of(image, 2) * 4096 + part_of(image, 0) * 64 + part_of(image, 1)]
        some = [rows[i] for i in tests['unseen'][:4]]
        inside = l.observation(loaded, some, DEV)[0][0]
        true = real(l.observation(loaded, [dict(r, sample=dict(r['sample'], images=r['picture'])) for r in some], DEV)[0][0])
        print('stored picture features against new ones, largest relative difference:', float((torch.linalg.vector_norm(cached(inside) - true) / torch.linalg.vector_norm(true)).detach()), flush=True)
        known = torch.cat((known, real(l.observation(loaded, [dict(rows[0], sample=dict(rows[0]['sample'], images=np.full_like(rows[0]['picture'], 128)))], DEV)[0][0]).detach().float()))  # The last one: a grey picture.
        expert.embed_image = lambda image: cached(image).to(image.dtype)
    if HARD:  # The best chance to need the picture (coordinator, 08:52Z): three quarters of the steps start from nearly pure noise, where the noised plan doesn't give the turn away; the wrist's roll counts five times until the jaws close.
        usual = type(policy.model).sample_time.__get__(policy.model)

        def noisy(count, device):
            high, times = torch.rand(count, device=device) < .75, usual(count, device)
            return torch.where(high, .8 + .199 * torch.rand(count, device=device), times).to(times.dtype)
        policy.model.sample_time = noisy
    if images:
        from so101.control_model.image_parts import image_parts  # As the training opens them, with its guard against the wrong gradient on the Mac's GPU.
        few = list(image_parts(policy.model, 4).values())
    optimizer = torch.optim.AdamW([dict(params=main, lr=rate, base=rate), *([dict(params=few, lr=rate / 3, base=rate / 3)] if few else []), *([dict(params=path, lr=rate * 5, base=rate * 5)] if path else [])], weight_decay=1e-10)
    rng, began, recent, order, follows = np.random.default_rng(1), time.time(), [], [], []
    print(time.strftime('%T'), name, 'rate', rate, '| learns', sum(p.numel() for p in main), '| picture part', sum(p.numel() for p in few), '| path at five times the rate', sum(p.numel() for p in path), flush=True)
    for step in range(STEPS + 1):
        if step % EVERY == 0 or stop():
            row = dict(name=name, rate=rate, images=images, start=START, step=step, loss=round(float(np.mean(recent[-50:])), 4) if recent else None, seconds=round(time.time() - began), **score(loaded))
            print(time.strftime('%T'), json.dumps(row), flush=True)
            with out.open('a') as file:
                file.write(json.dumps(row) + '\n')
            if KEEP and step:
                torch.save({k: v.detach().to('cpu', torch.float16) for k, v in policy.state_dict().items() if '.vlm.' not in k}, KEEP)  # For looking at, no model to play.
        if CACHE:
            follows.append(row['unseen']['follows']) if step % EVERY == 0 else None
            old = 1000 // EVERY
            if stop() or step == STEPS or len(follows) > old and step % EVERY == 0 and max(follows[-old:]) > .5 and max(follows[-old:]) <= max(follows[:-old]) + .02:
                print(time.strftime('%T'), 'step', step, 'largest joint change of the plan in 1.5 s, degrees:', json.dumps(reach(loaded, colour(len(known) - 1))), flush=True)
                break
        if stop():
            print('stops', flush=True)
            raise SystemExit
        if step == STEPS:
            break
        if step >= 500 and step % EVERY == 0 and max(row['learned']['slope'], row['learned']['follows']) < .05 and job != sys.argv[-1]:
            print('not learnt at step', step, '- the next one', flush=True)
            break
        some = []
        while len(some) < SCENES:
            if not order:
                order = [scenes['learned'][k] for k in rng.permutation(len(scenes['learned']))]
            some.append(order.pop())
        index = [i for s in some for i in by[s]]
        index = index[:len(index) // 2 * 2]
        batch = default_collate([sample(rows[i], statistics) for i in index])
        batch['images'] = batch['images'].float().div_(255)
        names = [rows[i]['scene'] for i in index]
        batch['noise_of'] = torch.tensor([names.index(s) for s in names])
        torch.manual_seed(step)
        if DEV == 'mps':
            torch.mps.manual_seed(step)
        for g in optimizer.param_groups:
            g['lr'] = g['base'] * min(1., (step + 1) / 50)
        optimizer.zero_grad(set_to_none=True)
        losses, _, _ = supervised_batch_losses(policy, batch, config, DEV, 'blind', False, 1., 1., 0., 0., micro_batch_size=MICRO, accumulate_gradients=True)
        size = float(torch.nn.utils.clip_grad_norm_([*main, *few, *path], 10))
        if not np.isfinite(size):
            raise SystemExit('not finite')
        optimizer.step()
        recent.append(float(losses['action_loss']))
    del policy, loaded, optimizer
    if DEV == 'mps':
        torch.mps.empty_cache()
