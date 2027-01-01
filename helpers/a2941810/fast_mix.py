"""The fast trainer on the full mix, from the winner on: ordinary windows and corrections in the winner's own draw (dump_mix.py) and, in every step, whole scenes in which only the lie of the piece differs.
The picture part stands still, so its answers are stored and a step costs a fraction of the usual one. Everything else learns as in the trainer; depth and box are taught on, the mask head stays the winner's.
usage: fast_mix.py features FOLDER [DEVICE] [PART/OF]     the stored answers of the picture part for every step file of FOLDER (goes on where it stopped)
       fast_mix.py train FOLDER NAME                      -> outputs/NAME/training/averaged, outputs/NAME/kept/STEP.pt, W/NAME.jsonl
Environment: UNTIL HH:MM[:SS] UTC (end of training), RATE 1e-4, LAST 1e-5, TURN .5 (weight of the scenes; ordinary 1, corrections .5), SCENES 8, WITH_STAY 7, ORDINARY 16, MICRO 16, EVERY 500, STEPS, DEV, GB, MORE_TURNS files."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time

W, ROOT, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
import torch
from torch.utils.data import default_collate

DRY = os.environ.get('DRY') == '1'  # A try on the processor beside somebody else's work: few of everything, and no way to the GPU, neither for torch nor for the renderer.
if DRY:
    from unittest.mock import MagicMock

    def closed(*args, **settings):
        raise SystemExit('something asked for the GPU')
    sys.modules.update({name: MagicMock() for name in ('mitsuba', 'drjit')})
    torch.backends.mps.is_available = lambda: False
    for part in ('synchronize', 'set_per_process_memory_fraction', 'driver_allocated_memory', 'recommended_max_memory'):
        setattr(torch.mps, part, closed)
    torch.mps.empty_cache, torch.mps.manual_seed = lambda: None, lambda seed: None  # torch seeds every device by itself; here nothing is to be woken for it.
    moved = torch.Tensor.to

    def careful(self, *args, **settings):
        if any('mps' in str(value) for value in (*args, *settings.values())):
            closed()
        return moved(self, *args, **settings)
    torch.Tensor.to = careful

import so101.train_entity_sim as trainer  # Before lie_probe, which would bring the older code.
import lie_probe as l
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.simulation_dataset import TASK_PROMPTS
from so101.short_round import RunningAverage
from so101.trajectory_data import decode_actions, decode_joints, encode_actions, encode_joints

assert 'code-closing' in trainer.__file__
number = lambda name, usual: type(usual)(os.environ.get(name, usual))
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
stopped = lambda: (W / 'mix_stop').exists() or (W / 'THERMAL-STOP').exists()
TABLE = 'model.history_time_embedding.weight'


def encoder(loaded, device):
    """``pictures (n, 1, 3, 240, 320) of bytes -> (n, 64, 960)``, as the model reads them."""
    policy = loaded[0]

    def read(images):
        prepared, _ = trainer.prepare_history_images(policy, (images.to(device).float() / 255))
        with torch.no_grad():
            return real(prepared[0]).float()
    real = policy.model.vlm_with_expert.embed_image
    return read


def features(folder, device='mps', part='0/1'):
    folder, (own, of) = Path(folder), map(int, part.split('/'))
    torch.set_num_threads(int(os.environ.get('THREADS', 1)))
    loaded = load_entity_checkpoint(ROOT / 'outputs' / l.WINNER, device)
    loaded[0].float().eval()
    read, began, done = encoder(loaded, device), time.time(), 0
    for k, file in enumerate(sorted(folder.glob('[0-9]*.pt'))):
        out = file.with_suffix('.npy')
        if k % of != own or out.exists():
            continue
        found = torch.load(file, weights_only=False)
        images = torch.cat([part['images'] for part in found.values()])
        answer = np.concatenate([read(images[i:i + 16]).cpu().numpy() for i in range(0, len(images), 16)]).astype(np.float16)
        temporary = file.with_name(f'part-{own}.npy')
        np.save(temporary, answer)
        temporary.replace(out)
        done += len(images)
        if k // of % 20 == 0:
            say(out.name, round((time.time() - began) / done, 3), 's a picture')
        if stopped():
            break
    say('features done', done)


def turn_rows():
    """The scenes to learn from and the ones to ask, the latter exactly as in learn_lie.py."""
    old, more = pickle.loads((W / 'lie-probe.pkl').read_bytes()), pickle.loads((W / 'lie-probe-more.pkl').read_bytes())
    place = {int(i): k for k, i in enumerate(np.load(l.OUT / 'winner-index.npy'))}
    first, second = np.load(l.OUT / 'winner-after.npy', mmap_mode='r'), np.load(l.OUT / 'more-after.npy', mmap_mode='r')
    for i, r in enumerate(old):
        r['answer'] = first[place[i]] if i in place else None
    for i, r in enumerate(more):
        r['answer'] = second[i]
    held = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0
    usable = lambda r: 'turned' in r['group'] and r['need'] is not None and r['sample']['entity_box'].any(0)[7]
    by = defaultdict(list)
    for r in filter(usable, old):
        by[r['group'], r['scene']].append(r)
    tests = {'unseen': sorted(k for k, v in by.items() if k[0] == 'U turned' and held(v[0]['pile']) and len(v) > 1), 'validation': sorted(k for k, v in by.items() if k[0] == 'V turned' and len(v) > 1)}
    asked = {by[k][0]['pile'] for own in tests.values() for k in own}
    tests = {name: [by[own[i]] for i in np.random.default_rng(4).permutation(len(own))[:number('SCORED', 45)]] for name, own in tests.items()}
    cut = {}
    for name in ('r4-scenes', 'r4-scenes-wide'):  # Less than 80% of the piece in the picture (21f1f7ff): its lie can't be read there.
        drop = set(json.loads((P / f'results/turn-data/{name}-cut-off.json').read_text())['drop'])
        cut.update({r['folder'].split('/')[-1]: name for s in json.loads((P / f'results/turn-data/{name}.json').read_text())['scenes'] for r in s['recordings'] if r['id'] in drop})
    learn, left = defaultdict(list), Counter()
    extra = [r for file in os.environ.get('MORE_TURNS', '').split() for r in pickle.loads(Path(file).read_bytes())]
    for r in [r for r in old if r['group'] == 'U turned'] + more + extra:
        why = 'cut off' if r['id'] in cut else 'asked or validation' if r['pile'] in asked or held(r['pile']) else '' if usable(r) else 'not usable'
        left[why or 'used'] += 1
        if not why:
            learn[r['scene']].append(r)
    learn = [v for _, v in sorted(learn.items()) if len(v) > 1]
    pairs = [([r for r in v if abs(r['need']) <= 8], [r for r in v if abs(r['need']) > 8]) for v in learn]
    say('turn answers', dict(left), '| scenes with a stay', sum(bool(a and b) for a, b in pairs), 'without', sum(not a for a, b in pairs))
    return [p for p in pairs if p[0] and p[1]], [p for p in pairs if len(p[1]) > 1 and not p[0]], tests


def turn_sample(r, statistics):
    last = encode_joints(r['applied'], r['limits']).astype(np.float32)
    shut = np.flatnonzero(r['wanted'][:, l.JAW] < l.CLOSED)
    until = int(shut[0]) if len(shut) else 50
    return dict({k: v for k, v in r['sample'].items() if k != 'images'}, roll_weight=np.where(np.arange(50) <= until, 5., 1.).astype(np.float32), noisy=np.float32(.75), number=r['number'],
                actions=encode_actions(encode_joints(r['wanted'], r['limits']).astype(np.float32), last, statistics).astype(np.float32), action_is_pad=np.zeros(50, bool),
                entity_box_valid=np.zeros(4, bool), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool), entity_camera_position=np.zeros((4, 3), np.float32), future_box=np.zeros((50, 4, 8), np.float32), future_box_known=np.zeros((50, 4), np.float32),
                **{f'future_{k}': np.zeros((50, 4), np.float32) for k in ('visibility', 'depth_m')}, **{f'future_{k}': np.zeros((50, 4), bool) for k in ('depth_valid', 'center_valid', 'shape_valid')}, task=TASK_PROMPTS['grasp'])


def colour(k):
    """The number of a stored answer travels through the model's own path as the colour of a plain picture."""
    k = torch.as_tensor(k)
    return torch.stack((k // 64 % 64, k % 64, k // 4096), -1).float().mul(4).add(2).div(255)[..., None, :, None, None].expand(*k.shape, 1, 3, 240, 320)


def part_of(batch, chosen):
    """Some windows of a stored batch."""
    pick = lambda v: v[chosen] if isinstance(v, torch.Tensor) else [v[i] for i in chosen]
    return {k: [pick(column) for column in v] if k == 'roles' else pick(v) for k, v in batch.items()}


class Guards:
    """What the coordinator wants asked every ~500 steps (10:19Z): ordinary held-out windows, closing and staying where the hand is right, following the lie on piles it hasn't seen."""

    def __init__(self, loaded, tests, device, number_of):
        from so101.control_model import dense_validation as d
        self.loaded, self.device, self.tests, self.d = loaded, device, tests, d
        d.BATCH = 16
        self.held = object.__new__(d.DenseValidationPanel)
        self.held.cache, self.held.members, self.held.commands = pickle.loads((W / 'panels-seen/held-exact.pkl').read_bytes())
        self.held.ds = type('Statistics', (), dict(normalization=lambda own: loaded[2]))()
        if DRY:
            self.held.cache, self.held.members, self.held.commands = self.held.cache[::72], self.held.members[::72], self.held.commands[::72]
        self.held.cache = [(dict(sample, images=colour(number_of((sample['images'] * 255).round().to(torch.uint8)))), seed) for sample, seed in self.held.cache]
        words, sys.argv = sys.argv, ['closing_check.py', 'play']
        import closing_check
        sys.argv = words
        if DRY:
            closing_check.states = closing_check.states[:4]
        self.closing = closing_check
        for s in closing_check.states:
            images = torch.as_tensor(np.asarray(s['sample']['images']))
            s['sample'] = dict(s['sample'], images=(colour(number_of(images)) * 255).round().to(torch.uint8).numpy())
        self.rows = {name: [dict(r, sample=dict(r['sample'], images=(colour(r['number']) * 255).round().to(torch.uint8).numpy())) for scene in own for r in scene] for name, own in tests.items()}

    def __call__(self):
        policy, config, statistics = self.loaded
        policy.eval()
        began, found = time.time(), {}
        with torch.no_grad():
            sampled, recorded = self.held.sampled_actions(policy, config, self.device, 'blind', (1., 1., .1), 0)
        a = self.d.action_error(np.abs(sampled - recorded), self.held.commands)
        found['ordinary'] = dict(all=round(a['arm_degrees'], 2), **{k: round(v['arm_degrees'], 2) for k, v in a['by_command'].items()})
        from so101.rollout_policy import BatchPolicy
        c, plans = self.closing, []
        decide = BatchPolicy(self.loaded, device=self.device, sizes=(c.SIZE,))
        for i in range(0, len(c.states), c.SIZE):
            some = c.states[i:i + c.SIZE]
            chunks, _ = decide.decide([s['sample'] for s in some], [s['seed'] for s in some])
            for s, chunk in zip(some, chunks, strict=True):
                limits = c.limits[s['trajectory']] if c.limits[s['trajectory']] is not None else c.common
                plans.append(decode_joints(decode_actions(chunk, encode_joints(s['applied'], limits).astype(np.float32), statistics), limits))
        plans = np.array(plans)
        roll = np.abs(np.degrees(plans[:, -1, 4] - np.array([s['applied'][4] for s in c.states])))
        found['hand right'] = dict(closes=int((plans[:, :, 5] < c.BELOW).any(1).sum()), of=len(plans), roll=round(float(roll.mean()), 1), over10=int((roll > 10).sum()))
        for name, rows in self.rows.items():
            turn, seed = [], lambda r, d: int(hashlib.sha256(f"{r['pile']}/{r['scene']}/{d}".encode()).hexdigest()[:7], 16)
            for low in range(0, len(rows), 16):
                some = rows[low:low + 16]
                chunks = l.ways(self.loaded, some, np.array([[seed(r, d) for d in range(2)] for r in some]), self.device)
                turn += [np.mean([l.turn_of(decode_joints(decode_actions(x, encode_joints(r['applied'], r['limits']).astype(np.float32), statistics), r['limits']), r['applied']) for x in chunks[:, k]]) for k, r in enumerate(some)]
            ideal, need, scene = [l.turn_of(r['wanted'], r['applied']) for r in rows], np.array([r['need'] for r in rows]), defaultdict(list)
            for i, r in enumerate(rows):
                scene[r['scene']].append(i)
            pairs = [l.between(turn[a], turn[b]) / l.between(ideal[a], ideal[b]) for own in scene.values() for x, a in enumerate(own) for b in own[x + 1:] if 10 <= abs(l.between(ideal[a], ideal[b])) <= 75]
            big = np.abs(need) >= 10
            found[name] = dict(follows=round(float(np.median(pairs)), 3), slope=round(float(np.dot(np.array(turn)[big], need[big]) / np.dot(need[big], need[big])), 3), right=round(float(np.mean(np.sign(np.array(turn)[big]) == np.sign(need[big]))), 2), pairs=len(pairs))
        policy.train()
        return dict(found, seconds=round(time.time() - began))


def saved(policy, names=None):
    """The weights on the processor, as they are: turned into fewer bits in the same step, the Mac's GPU has overwritten a small table of the living model."""
    return {k: v.detach().cpu().clone() for k, v in policy.state_dict().items() if names is None or k in names}


def train(folder, name):
    device, until = number('DEV', 'mps'), os.environ.get('UNTIL', '')
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(number('GB', 44) * 1e9 / torch.mps.recommended_max_memory())
    else:
        torch.set_num_threads(number('THREADS', 4))
    out = ROOT / 'outputs' / name
    out.mkdir(parents=True, exist_ok=False)
    (out / 'kept').mkdir()
    with_stay, only_turns, tests = turn_rows()
    if DRY:
        with_stay, only_turns, tests = with_stay[::60], only_turns[::100], {k: v[:3] for k, v in tests.items()}
    files = sorted(Path(folder).glob('[0-9]*.npy'))
    files = files[:number('FILES', len(files))]
    stored, answers, units, begins = [], [], [], 0  # A unit: a stored batch of corrections and the ordinary windows drawn with it.
    for number_file, file in enumerate(files):
        found = torch.load(file.with_suffix('.pt'), weights_only=False)
        for part in found.values():
            part.pop('images')
        stored.append(found)
        answers.append(np.load(file))
        assert len(answers[-1]) == sum(len(part['task']) for part in found.values()) and list(found)[0] == 'ordinary'
        units += [(number_file, name, begins, 32 + 16 * k, k, len(found) - 1) for k, name in enumerate(list(found)[1:])]
        begins += len(answers[-1])
    loaded = load_entity_checkpoint(ROOT / 'outputs' / l.WINNER, device)
    policy, config, statistics = loaded
    if not DRY:
        policy.float()
    read, extra, sure = encoder(loaded, device), [], []
    first = begins

    def number_of(images):
        images = images.reshape(-1, 1, 3, 240, 320)
        assert len(images) == 1
        extra.append(read(images).cpu().numpy().astype(np.float16)[0])
        return first + len(extra) - 1
    turns = [r for pair in with_stay + only_turns for side in pair for r in side] + [r for own in tests.values() for scene in own for r in scene]
    fresh = [r for r in turns if r.get('answer') is None]
    for low in range(0, len(fresh), 16):
        some = fresh[low:low + 16]
        for r, answer in zip(some, read(torch.from_numpy(np.stack([r['sample']['images'] for r in some]))).cpu().numpy().astype(np.float16)):
            r['answer'] = answer
    for r in turns:
        extra.append(np.asarray(r['answer']))
        r['number'] = first + len(extra) - 1
    for r in turns[::max(1, len(turns) // 8)]:  # The stored answers are the ones it would give now.
        now = read(torch.from_numpy(r['sample']['images'][None])).cpu().numpy()[0]
        sure.append(float(np.linalg.norm(now - r['answer']) / np.linalg.norm(now)))
    now = read(torch.load(files[-1].with_suffix('.pt'), weights_only=False)['ordinary']['images'][:4]).cpu().numpy()
    sure += [float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(now, answers[-1][:4])]
    say('stored answers against new ones, largest relative difference', max(sure))
    assert max(sure) < .02
    guards = Guards(loaded, tests, device, number_of)
    known = torch.from_numpy(np.concatenate((*answers, np.stack(extra)))).to(device)
    del answers
    say(len(files) * 32, 'ordinary windows,', len(units) * 16, 'corrections,', len(turns), 'turn answers; stored', round(known.numel() * 2 / 1e9, 1), 'GB')
    expert = policy.model.vlm_with_expert
    digit = lambda image, c: (((image[:, c, 400, 256] + 1) * 127.5 - 2) / 4).round().long()
    expert.embed_image = lambda image: known[digit(image, 2) * 4096 + digit(image, 0) * 64 + digit(image, 1)].to(image.dtype)
    policy.train()
    policy.model.box_to_base = .78
    for p in expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    path = trainer.picture_side(policy)
    apart = {id(p) for p in path}
    main = [p for p in policy.parameters() if p.requires_grad and id(p) not in apart]
    high, low, turn_weight, scenes, stays, ordinary, micro, every, steps = number('RATE', 1e-4), number('LAST', 1e-5), number('TURN', .5), number('SCENES', 8), number('WITH_STAY', 7), number('ORDINARY', 16), number('MICRO', 16), number('EVERY', 500), number('STEPS', 10 ** 9)
    optimizer = torch.optim.AdamW([dict(params=main, times=1.), dict(params=path, times=number('PATH_TIMES', 5.))], lr=high, weight_decay=1e-10)
    average = RunningAverage(policy, number('AVERAGE', 400), 0)
    learned = {k for k, p in policy.named_parameters() if p.requires_grad}
    rng, order, queue, recent, log = np.random.default_rng(number('SEED', 7)), [], {True: [], False: []}, defaultdict(list), W / f'{name}.jsonl'
    settings = dict(rate=high, last=low, turn=turn_weight, scenes=scenes, with_stay=stays, ordinary=ordinary, every=every, files=len(files), learns=sum(p.numel() for p in main + path), path=sum(p.numel() for p in path), until=until)
    say(name, json.dumps(settings))
    before, begin, limit = saved(policy, {TABLE})[TABLE], time.time(), None
    if until:
        clock = [int(x) for x in until.split(':')]
        now = time.gmtime()
        limit = begin + (clock[0] - now.tm_hour) * 3600 + (clock[1] - now.tm_min) * 60 + (clock[2] if len(clock) > 2 else 0) - now.tm_sec
        assert limit > begin
    share = lambda step: max(step / steps, (time.time() - begin) / (limit - begin) if limit else 0.)

    def next_of(kind, pool):
        if not queue[kind]:
            queue[kind] = list(rng.permutation(len(pool)))
        return pool[queue[kind].pop()]

    def judge(step):
        with average.in_place():
            row = dict(step=step, share=round(share(step), 3), rate=optimizer.param_groups[0]['lr'], loss={k: round(float(np.mean(v[-100:])), 4) for k, v in recent.items()}, **guards())
            if step:
                kept = saved(policy, learned)
                torch.save(kept, out / 'kept' / f'{step:06d}.pt')
        apart = float((saved(policy, {TABLE})[TABLE] - before).abs().max())
        row['table_moved'] = round(apart, 4)
        with log.open('a') as file:
            file.write(json.dumps(row) + '\n')
        say(json.dumps(row))
        assert apart < 1, 'the table of the past states is damaged'
    step = 0
    while True:
        over = share(step) >= 1 or stopped()
        if step % every == 0 and not (DRY and step == 0) or over:
            judge(step)
        if over:
            break
        done = share(step)
        rate = high * min(1., (step + 1) / 100) if done < .4 else low + (high - low) * .5 * (1 + np.cos(np.pi * (done - .4) / .6))
        for group in optimizer.param_groups:
            group['lr'] = rate * group['times']
        if not order:
            order, halves = list(rng.permutation(len(units))), [rng.permutation(32) for _ in stored]
        place, name_of, start, offset, k, of = units[order.pop()]
        half = halves[place] if of == 1 else np.array_split(halves[place], of)[k]  # Two batches of corrections share one of ordinary windows.
        chosen = sorted(half[:ordinary].tolist())
        usual = dict(part_of(stored[place]['ordinary'], chosen), images=colour(start + torch.tensor(chosen)))
        corrected = dict(stored[place][name_of], images=colour(start + offset + torch.arange(16)))
        if DRY:
            corrected = part_of(corrected, [0, 1])
            corrected['noise_of'] = torch.tensor([0, 1])
        some, noise = [], []
        for k in range(scenes):
            stay, turn = next_of(True, with_stay) if k < stays or not only_turns else next_of(False, only_turns)
            two = [stay[rng.integers(len(stay))], turn[rng.integers(len(turn))]] if stay else [turn[i] for i in rng.permutation(len(turn))[:2]]
            some += two
            noise += [2 * k, 2 * k]
        scene = default_collate([turn_sample(r, statistics) for r in some])
        scene.update(images=colour(scene.pop('number')), noise_of=torch.tensor(noise))
        torch.manual_seed(step + number('SEED', 7) * 10 ** 6)
        if device == 'mps':
            torch.mps.manual_seed(step + number('SEED', 7) * 10 ** 6)
        optimizer.zero_grad(set_to_none=True)
        for kind, batch, weight in (('ordinary', usual, 1.), ('corrections', corrected, .5), ('turn', scene, turn_weight)):
            losses, _, _ = trainer.supervised_batch_losses(policy, batch, config, device, 'blind', False, 1., 1., 1., .1, micro_batch_size=micro, accumulate_gradients=True, loss_scale=weight, depth=(.02, .8))
            recent[kind].append(float(losses['action_loss']))
        size = float(torch.nn.utils.clip_grad_norm_([*main, *path], 10))
        if not np.isfinite(size):
            raise SystemExit('not finite')
        optimizer.step()
        average.update()
        step += 1
        if step in (20, 100):
            say('step', step, round((time.time() - begin) / step, 2), 's each so far', '| memory', round(torch.mps.driver_allocated_memory() / 1e9, 1) if device == 'mps' else '', 'GB')
    winner, new = ROOT / 'outputs' / l.WINNER, out / 'training/averaged'
    write_model(torch.load(out / 'kept' / f'{step:06d}.pt', weights_only=True), new)
    say('DONE', step, 'steps', new)


def write_model(taught, new):
    """The winner's folder with the taught weights in it, for the player and the checks."""
    winner = ROOT / 'outputs' / l.WINNER
    state = torch.load(winner / 'model.pt', map_location='cpu', weights_only=True)
    assert set(taught) <= set(state), sorted(set(taught) - set(state))[:4]
    for key, value in taught.items():
        assert torch.isfinite(value).all() and value.shape == state[key].shape, key
        state[key] = value.to(state[key].dtype)
    new.mkdir(parents=True, exist_ok=False)
    for file in winner.iterdir():
        if file.name != 'model.pt':
            shutil.copy2(file, new / file.name)
    torch.save(state, new / 'model.pt')


def model(kept, name):
    write_model(torch.load(kept, weights_only=True), ROOT / 'outputs' / name / 'training/averaged')


if __name__ == '__main__':
    dict(features=features, train=train, model=model)[sys.argv[1]](*sys.argv[2:])
