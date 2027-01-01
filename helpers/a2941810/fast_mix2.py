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
import quick
import push_scenes
import side_windows
import mask_part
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
    asked |= set(json.loads((P / 'results/turn-data/guard-piles-short-60.json').read_text())['piles'])  # The fixed short play judges on these.
    tests = {name: [by[own[i]] for i in np.random.default_rng(4).permutation(len(own))[:number('SCORED', 45)]] for name, own in tests.items()}
    cut = {}
    for name in ('r4-scenes', 'r4-scenes-wide'):  # Less than 80% of the piece in the picture (21f1f7ff): its lie can't be read there.
        drop = set(json.loads((P / f'results/turn-data/{name}-cut-off.json').read_text())['drop'])
        cut.update({r['folder'].split('/')[-1]: name for s in json.loads((P / f'results/turn-data/{name}.json').read_text())['scenes'] for r in s['recordings'] if r['id'] in drop})
    learn, left = defaultdict(list), Counter()
    extra = [r for file in os.environ.get('MORE_TURNS', '').split() for r in pickle.loads(Path(file).read_bytes())]
    of = {r['id']: r['folder'].split('/')[-1] for file in (P / 'results/turn-data').glob('*scenes*.json') for d in [json.loads(file.read_text())] if isinstance(d, dict) and 'scenes' in d for s in d['scenes'] for r in s['recordings'] if r.get('folder')}
    here = {r['id'] for r in extra}  # A new answer replaces old ones only if it is there itself.
    replaced, unknown = set(), 0
    for file in os.environ.get('REPLACES', '').split():
        for s in json.loads(Path(file).read_text())['scenes']:
            if sum(r['folder'].split('/')[-1] in here for r in s['recordings']) > 1:
                replaced |= {of.get(i, i.split('/')[-1]) for i in s.get('replaces', [])}
                unknown += sum(i not in of for i in s.get('replaces', []))
    say('old answers replaced by new ones on the same states', len(replaced), '| ids not in any list', unknown)
    cut.update(dict.fromkeys(replaced, 'replaced'))
    for r in [r for r in old if r['group'] == 'U turned'] + more + extra:
        why = cut[r['id']] == 'replaced' and 'replaced' or 'cut off' if r['id'] in cut else 'asked or validation' if r['pile'] in asked or held(r['pile']) else '' if usable(r) else 'not usable'
        left[why or 'used'] += 1
        if not why:
            learn[r['scene']].append(r)
    learn = [v for _, v in sorted(learn.items()) if len(v) > 1]
    stay = lambda r: r['stay'] if 'stay' in r else abs(r['need']) <= 8  # The small ones turn by 6 degrees already.
    pairs = [([r for r in v if stay(r)], [r for r in v if not stay(r)]) for v in learn]
    names = {s['scene'] for file in os.environ.get('SMALL', '').split() for s in json.loads(Path(file).read_text())['scenes'] if s.get('kind') == 'small'}
    small = [p for p in pairs if p[0] and p[1] and p[0][0]['scene'].split(' ', 1)[-1] in names]  # The hand stands still beside the piece and lacks a few degrees, or none.
    pairs = [p for p in pairs if not any(p is q for q in small)]
    say('small scenes', len(small), 'of', len(names), 'listed')
    say('turn answers', dict(left), '| scenes with a stay', sum(bool(a and b) for a, b in pairs), 'without', sum(not a for a, b in pairs))
    near = [r for file in os.environ.get('NEAR', '').split() for r in pickle.loads(Path(file).read_bytes())]  # Single windows of the same recordings at other moments (turn_render.py).
    near = [r for r in near if r['need'] is not None and r['sample']['entity_box'].any(0)[7] and r['id'] not in cut and r['pile'] not in asked]
    measure, taught = quick.Quick(), [r for v in learn for r in v] + near
    first, way, drop, turned = measure([r['wanted'] for r in taught], [r['applied'] for r in taught])
    for r, does, f, w in zip(taught, quick.kind(first, way, drop, turned), first, way):  # What the rows that are carried out do.
        r['does'], r['first'], r['way'] = str(does), int(f), float(w)
        r['middling'] = bool(5 < abs(np.degrees(r['wanted'][-1, 4] - r['applied'][4])) <= 20 and not 0 <= f < 15 and does not in ('waits', 'closed'))  # A hand nearly right that the planner still turns, not closing yet: rare among the single windows, nine in ten of which beside the piece turn by nothing.
    tests['single'], near = [[r] for r in near if held(r['pile'])], [r for r in near if not held(r['pile'])]
    if number('MIDDLES', 0):
        own = [r for (r,) in tests['single'] if r['middling']]
        tests['middle'], of_pile = [], Counter()
        for i in np.random.default_rng(8).permutation(len(own)):  # At most two of a pile: before, 120 windows came from 56 piles and a few piles made the number.
            if of_pile[own[i]['pile']] < 2 and len(tests['middle']) < 160:
                of_pile[own[i]['pile']] += 1
                tests['middle'].append([own[i]])
        own = [r for (r,) in tests['single'] if abs(np.degrees(r['wanted'][-1, 4] - r['applied'][4])) <= 2 and r['first'] >= 0]
        tests['middle'] += [[own[i]] for i in np.random.default_rng(9).permutation(len(own))[:80]]  # Hands that are right: they are to stay so while the others learn to turn.
    tests['single'] = [own for own in tests['single'] if own[0]['group'] != 'N turning']
    order = np.random.default_rng(6).permutation(len(tests['single']))
    closing, open_yet = ([tests['single'][i] for i in order if ask(tests['single'][i][0])][:160] for ask in (lambda r: 0 <= r['first'] < 15, lambda r: r['first'] >= 30))  # The planner closes the jaws in the rows that are carried out; it doesn't begin for a second.
    tests['single'] = closing + open_yet
    listed = json.loads((P / 'results/turn-data/draw-less-20261229.json').read_text())
    fewer = {of[i] for i in listed['turns'] + listed['stays_alone'] if i in of}
    for v in learn:
        for r in v:
            r['rate'] = number('WAITING', .25) if r['id'] in fewer or r['does'] == 'waits' and not stay(r) else 1.
    say('drawn less', sum(r['rate'] < 1 for v in learn for r in v), 'of', sum(map(len, learn)), 'turn answers; listed by 21f1f7ff', len(fewer), 'of', len(listed['turns'] + listed['stays_alone']), 'found')
    say('single windows', dict(Counter(r['group'] + ' ' + r['does'] for r in near)), '| to ask, on piles never taught', len(tests['single']))
    near = [r for r in near if r['does'] != 'waits']
    return [p for p in pairs if p[0] and p[1]], [p for p in pairs if len(p[1]) > 1 and not p[0]], tests, near, small


def turn_sample(r, statistics):
    # Counted from the last order the arm carried out, as the model is told it and as its plans are read. The last one asked for lies 1 to 2 degrees off in shoulder and elbow, which make up for the arm's sag.
    last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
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
        self.single, self.middle, self.measure, self.pushes = self.rows.pop('single', []), self.rows.pop('middle', []), quick.Quick(), []
        self.mixed, self.sides, self.masks = [], [], None

    def __call__(self):
        policy, config, statistics = self.loaded
        policy.eval()
        began, found = time.time(), {}
        with torch.no_grad():
            sampled, recorded = self.held.sampled_actions(policy, config, self.device, 'blind', (1., 1., .1), 0)
        a = self.d.action_error(np.abs(sampled - recorded), self.held.commands)
        found['ordinary'] = dict(all=round(a['arm_degrees'], 2), **{k: round(v['arm_degrees'], 2) for k, v in a['by_command'].items()})
        found['ordinary, plan minus answer by joint'] = (sampled - recorded).mean((0, 1)).round(2).tolist()  # With its sign: a constant fault in the answers shows here and hardly in the mean error.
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
        begins = plans[:, :15, 5].min(1) < np.array([s['applied'][5] for s in c.states]) - .1
        found['hand right'] = dict(closes=int((plans[:, :, 5] < c.BELOW).any(1).sum()), of=len(plans), roll=round(float(roll.mean()), 1), over10=int((roll > 10).sum()), begins_in_rows_0_14=round(float(begins.mean()), 3), shut_in_rows_0_14=round(float((plans[:, :15, 5] < c.BELOW).any(1).mean()), 3))
        single = [r for r in self.single]
        if single:  # The main guard against putting it off, and against closing too early: the planner's own answer stands beside each.
            made = []
            for low in range(0, len(single), 16):
                some = single[low:low + 16]
                chunks = l.ways(self.loaded, some, np.array([[int(hashlib.sha256(f"{r['id']}/{r.get('tick', r['first'])}/{d}".encode()).hexdigest()[:7], 16) for d in range(2)] for r in some]), self.device)
                for k, r in enumerate(some):
                    last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
                    made.append([decode_joints(decode_actions(x, last, statistics), r['limits']) for x in chunks[:, k]])
            made = np.array(made)  # [state, noise, row, joint] in radians.
            orders, planner = np.array([r['applied'] for r in single]), np.array([r['first'] for r in single])
            does = [self.measure(made[:, d], orders) for d in range(made.shape[1])]
            soon, way = np.mean([(f >= 0) & (f < 15) for f, *_ in does], 0), np.mean([own[1] for own in does], 0)
            waits = np.mean([quick.kind(*own) == 'waits' for own in does], 0)
            true, still_open = (planner >= 0) & (planner < 15), planner >= 30
            theirs = np.array([r['way'] for r in single])
            found['closing in rows 0-14'] = dict(where_the_planner_does=round(float(soon[true].mean()), 3) if true.any() else None, of=int(true.sum()), too_early=round(float(soon[still_open].mean()), 3) if still_open.any() else None, of_open=int(still_open.sum()), way=round(float(np.median(way[still_open])), 1) if still_open.any() else None, planners_way=round(float(np.median(theirs[still_open])), 1) if still_open.any() else None,
                                                 waits=round(float(waits[still_open].mean()), 3) if still_open.any() else None, planner_waits=round(float(np.mean([r['does'] == 'waits' for r in single if r['first'] >= 30])), 3) if still_open.any() else None)
        if self.middle:  # Does it still turn a hand that is nearly right? Piles never taught, the planner turns by 5 to 20 degrees.
            made, theirs = [], np.degrees([r['wanted'][-1, 4] - r['applied'][4] for r in self.middle])
            for low in range(0, len(self.middle), 16):
                some = self.middle[low:low + 16]
                chunks = l.ways(self.loaded, some, np.array([[int(hashlib.sha256(f"{r['id']}/{r.get('tick', r['first'])}/{d}".encode()).hexdigest()[:7], 16) for d in range(2)] for r in some]), self.device)
                for k, r in enumerate(some):
                    last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
                    made.append(np.mean([np.degrees(decode_joints(decode_actions(x, last, statistics), r['limits'])[-1, 4] - r['applied'][4]) for x in chunks[:, k]]))
            made, right = np.array(made), np.array([not r['middling'] for r in self.middle])
            if right.any():
                found['hands that are right, planner turns up to 2 degrees'] = dict(turn=round(float(np.abs(made[right]).mean()), 2), over5=round(float((np.abs(made[right]) > 5).mean()), 3), of=int(right.sum()))
            made, theirs = made[~right], theirs[~right]
            if len(made):
                small, name_of = np.abs(made) <= 25, np.array([r['pile'] for r in self.middle if r['middling']])
                slope, rng = lambda i: float(np.dot(made[i], theirs[i]) / max(np.dot(theirs[i], theirs[i]), 1e-6)), np.random.default_rng(0)
                spread = [slope(np.concatenate([np.flatnonzero(name_of == p) for p in rng.choice(np.unique(name_of), len(np.unique(name_of)))])) for _ in range(400)]
                found['turns of 5 to 20 degrees'] = dict(slope=round(slope(np.arange(len(made))), 3), range=np.percentile(spread, (2.5, 97.5)).round(2).tolist(), turns_over_25=round(float((~small).mean()), 3), slope_without_those=round(slope(np.flatnonzero(small)), 3), middle_share=round(float(np.median(made / theirs)), 3), right_way=round(float((made * theirs > 0).mean()), 3), hardly_turns=round(float((np.abs(made) < 2).mean()), 3), left=round(float(np.abs(theirs - made).mean()), 1), of=len(made), piles=len({r['pile'] for r in self.middle if r['middling']}))
        for name, rows in self.rows.items():
            off, turn, seed = [], [], lambda r, d: int(hashlib.sha256(f"{r['pile']}/{r['scene']}/{d}".encode()).hexdigest()[:7], 16)
            for low in range(0, len(rows), 16):
                some = rows[low:low + 16]
                chunks = l.ways(self.loaded, some, np.array([[seed(r, d) for d in range(2)] for r in some]), self.device)
                turn += [np.mean([l.turn_of(decode_joints(decode_actions(x, encode_joints(r['applied'], r['limits']).astype(np.float32), statistics), r['limits']), r['applied']) for x in chunks[:, k]]) for k, r in enumerate(some)]
                for k, r in enumerate(some):
                    last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
                    off += [(decode_actions(x, last, statistics) - encode_joints(r['wanted'], r['limits'])).mean(0) for x in chunks[:, k]]
            found[f'{name}, plan minus answer by joint'] = np.mean(off, 0).round(2).tolist()
            ideal, need, scene = [l.turn_of(r['wanted'], r['applied']) for r in rows], np.array([r['need'] for r in rows]), defaultdict(list)
            for i, r in enumerate(rows):
                scene[r['scene']].append(i)
            pairs = [l.between(turn[a], turn[b]) / l.between(ideal[a], ideal[b]) for own in scene.values() for x, a in enumerate(own) for b in own[x + 1:] if 10 <= abs(l.between(ideal[a], ideal[b])) <= 75]
            big = np.abs(need) >= 10
            found[name] = dict(follows=round(float(np.median(pairs)), 3), slope=round(float(np.dot(np.array(turn)[big], need[big]) / np.dot(need[big], need[big])), 3), right=round(float(np.mean(np.sign(np.array(turn)[big]) == np.sign(need[big]))), 2), pairs=len(pairs))
        if self.pushes:  # Same moment, other goal: does the place the hand is planned to go to, where the planner lands or at the plan's end, move as the planner's?
            rows, places, right = [x for own in self.pushes for x in own], [], []
            hand = lambda chunk, last: np.array([self.measure.robot.hand(q)[:2] for q in quick.radians(decode_actions(np.asarray(chunk, np.float32)[..., :6], last, statistics))]) * 1000
            for low in range(0, len(rows), 16):
                some = [dict(sample=dict(x['sample'], images=(colour(x['number']) * 255).round().to(torch.uint8).numpy(), **{k: np.asarray(x['sample'][k]) for k in ('history_state', 'history_action', 'entity_mask', 'entity_box', 'entity_visibility')}), task=x['sample']['task']) for x in rows[low:low + 16]]
                chunks = l.ways(self.loaded, some, np.array([[int(hashlib.sha256(f"{x['facts']['decision_tick']}/{x['pile']}/{d}".encode()).hexdigest()[:7], 16) for d in range(2)] for x in rows[low:low + 16]]), self.device)
                for k, x in enumerate(rows[low:low + 16]):
                    last = (np.asarray(x['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
                    places.append(np.mean([hand(c, last)[x['until'] - 1] for c in chunks[:, k]], 0))
                    right.append(hand(x['sample']['actions'], last)[x['until'] - 1])
            shares, at, new = [], 0, []
            for own in self.pushes:
                here = push_scenes.follows(np.array(places[at:at + len(own)]), np.array(right[at:at + len(own)]))
                shares += here
                new += [own[0]['facts']['source'] != 'push-goals-old'] * len(here)  # Most of the old scenes are in the winner's corrections (round-3-addition-G): there it may remember.
                at += len(own)
            middle = lambda which: round(float(np.median([s for s, n in zip(shares, new) if n == which])), 3) if which in new else None
            found['landing follows the goal'] = dict(new_scenes=middle(True), new_pairs=sum(new), old_scenes_partly_remembered=middle(False), old_pairs=len(new) - sum(new), off_mm=round(float(np.median(np.linalg.norm(np.array(places) - np.array(right), axis=1))), 1))
        if self.masks:  # Does the training-only mask lie on the told piece, on piles it is never taught on?
            found['mask in heaps of 40 and more'] = self.masks.judged()
        if self.sides:  # Hands low beside the piece in heaps of 40 and more, piles never taught here (side_windows.py).
            made = []
            for low in range(0, len(self.sides), 16):
                some = self.sides[low:low + 16]
                made.append(l.ways(self.loaded, [dict(sample=dict(x['sample'], images=(colour(x['number']) * 255).round().to(torch.uint8).numpy(), **{k: np.asarray(x['sample'][k]) for k in ('history_state', 'history_action', 'entity_mask', 'entity_box', 'entity_visibility')}), task=x['sample']['task']) for x in some],
                                   np.array([[int(hashlib.sha256(f"{x['id']}/{x['first']}/{d}".encode()).hexdigest()[:7], 16) for d in range(2)] for x in some]), self.device))
            found['sideways in heaps of 40 and more'] = side_windows.judged(self.sides, np.concatenate(made, 1), statistics)
        if self.mixed:  # Same state and piece, several commands, piles never taught: does the hand's way in the first second part between grasp and push as the planner's does, and between two pushes with other goals?
            rows, places, right = [x for own in self.mixed for x in own], [], []
            after = lambda chunk, last: self.measure.robot.hand(quick.radians(decode_actions(np.asarray(chunk, np.float32)[..., :6], last, statistics))[29])[:3] * 1000
            for low in range(0, len(rows), 16):
                part = rows[low:low + 16]
                some = [dict(sample=dict(x['sample'], images=(colour(x['number']) * 255).round().to(torch.uint8).numpy(), **{k: np.asarray(x['sample'][k]) for k in ('history_state', 'history_action', 'entity_mask', 'entity_box', 'entity_visibility')}), task=x['sample']['task']) for x in part]
                chunks = l.ways(self.loaded, some, np.array([[int(hashlib.sha256(f"{x['facts']['decision_tick']}/{x['pile']}/{d}".encode()).hexdigest()[:7], 16) for d in range(2)] for x in part]), self.device)  # The same noise for all answers of a state.
                for k, x in enumerate(part):
                    last = (np.asarray(x['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
                    places.append(np.mean([after(c, last) for c in chunks[:, k]], 0))
                    right.append(after(x['sample']['actions'], last))
            at, parted, sides = 0, [], []
            for own in self.mixed:
                p, r, task = np.array(places[at:at + len(own)]), np.array(right[at:at + len(own)]), [x['sample']['task'] for x in own]
                at += len(own)
                for a in range(len(own)):
                    for b in range(a):
                        if task[a] != task[b]:
                            parted += push_scenes.follows(p[[a, b]], r[[a, b]])
                        elif task[a] == 'push' and '/above-' in str(own[0]['facts'].get('folder', '')) + str(own[1]['facts'].get('folder', '')):
                            sides += push_scenes.follows(p[[a, b]][:, :2], r[[a, b]][:, :2])
            tell = lambda some: dict(middle=round(float(np.median(some)), 3), under_a_quarter=round(float((np.array(some) < .25).mean()), 2), pairs=len(some)) if some else None
            found['same state, way in 1 s against the planner'] = dict(grasp_against_push=tell(parted), side_follows_the_goal_from_above=tell(sides))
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
    with_stay, only_turns, tests, near, small = turn_rows()
    if DRY:
        with_stay, only_turns, tests, near = with_stay[::60], only_turns[::100], {k: v[:2] + v[-1:] for k, v in tests.items()}, near[::6]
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
    policy.float()  # In the trial too: half precision is many times slower on the processor.
    read, extra, sure = encoder(loaded, device), [], []
    first = begins

    def number_of(images):
        images = images.reshape(-1, 1, 3, 240, 320)
        assert len(images) == 1
        extra.append(read(images).cpu().numpy().astype(np.float16)[0])
        return first + len(extra) - 1
    fresh_ones, known_from = [], {}
    for file in os.environ.get('FRESH', '').split():  # Corrections of the newest own attempts, whole samples (fresh_render.py). A recording that is in two sets counts once.
        for x in torch.load(file, weights_only=False):
            if known_from.setdefault(x.get('folder') or x['id'], file) == file:
                fresh_ones.append(x)
    unwanted = {line.split()[0].split('/')[-1] for file in P.glob('other-commands/*/pushes-views/leave-out-touches-early.txt') for line in file.read_text().splitlines() if line.strip()}  # The hand moves the piece before the actual stroke.
    before_that = len(fresh_ones)
    fresh_ones = [x for x in fresh_ones if x['id'] not in unwanted and x.get('folder') not in unwanted]
    say('fresh windows left out, the hand touches early', before_that - len(fresh_ones), '| recordings listed', len(unwanted))
    present, in_place = {x['id'] for x in fresh_ones}, {}
    for file in P.glob('results/dagger-*/replaces.json'):  # {new recording: old recording}, both to the same moment: never both, and the old one only goes if the new one is there.
        in_place.update({old: new for new, old in json.loads(file.read_text()).items() if new in present})
    before_that = len(fresh_ones)
    fresh_ones = [x for x in fresh_ones if x['id'] not in in_place]
    say('fresh windows whose recording has a new answer, left out', before_that - len(fresh_ones), '| recordings with a new answer here', len(in_place))
    if fresh_ones:  # The same measure as for the turned answers: a grasp window in which nothing happens in the rows carried out is not taught; one that a list names (hardly nearer in the first half second) is drawn at a quarter.
        slow = {line.split()[0].split('/')[-1] for file in P.glob('results/dagger-*/draw-less.txt') for line in file.read_text().splitlines() if line.strip()} | {str(r if isinstance(r, str) else r.get('id') or r.get('recording_id')).split('/')[-1] for file in P.glob('results/dagger-*/little-way.json') for r in json.loads(file.read_text())['recordings']}
        lasts = np.array([np.asarray(x['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean']) for x in fresh_ones])
        plans = np.stack([decode_actions(np.asarray(x['sample']['actions'], np.float32)[..., :6], last.astype(np.float32), statistics) for x, last in zip(fresh_ones, lasts)])
        does = quick.kind(*quick.Quick()(quick.radians(plans), quick.radians(lasts)))
        say('fresh grasp windows', dict(Counter(str(d) for d, x in zip(does, fresh_ones) if x['sample']['task'] == 'grasp')), '| recordings listed to be drawn less', len(slow))
        fresh_ones = [dict(x, rate=.25 if x['id'] in slow or x.get('folder') in slow else 1.) for d, x in zip(does, fresh_ones) if not (d == 'waits' and x['sample']['task'] == 'grasp')]
    pushed = [x for file in os.environ.get('PUSH', '').split() for x in torch.load(file, weights_only=False)]  # Push scenes: one moment, several goals (fresh_render.py with a set of its own).
    if DRY:
        pushed, small = sorted(pushed, key=lambda x: x['pile'])[:16], small[:4]
    side_ones = [x for file in os.environ.get('SIDE', '').split() for x in torch.load(file, weights_only=False)]  # Hands low beside the piece, with a draw of their own.
    masks_wanted, take, watch = number('MASKS', 0), None, None
    if masks_wanted:
        take, watch = mask_part.keep_picture(policy)
    for low in range(0, len(fresh_ones + pushed + side_ones), 16):
        part = (fresh_ones + pushed + side_ones)[low:low + 16]
        for x, answer in zip(part, read(torch.stack([x['sample'].pop('images') for x in part])).cpu().numpy().astype(np.float16)):
            extra.append(answer)
            x['number'] = first + len(extra) - 1
        if masks_wanted and any((x.get('masks') or {}).get('target_mask') is not None for x in part):
            for x, patches, tokens in zip(part, *take()):
                if (x.get('masks') or {}).get('target_mask') is not None:
                    x['patches'], x['tokens'] = patches.clone(), tokens.clone()
    if watch:
        watch.remove()
    turns = near + [r for pair in with_stay + only_turns + small for side in pair for r in side] + [r for own in tests.values() for scene in own for r in scene]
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
    if os.environ.get('START'):  # Goes on from kept weights; the optimizer begins anew.
        taught, own = torch.load(os.environ['START'], map_location='cpu', weights_only=False), dict(policy.named_parameters())
        before_it = taught.get('optimizer')  # A state.pt goes on with its optimizer, kept weights with a new one.
        taught = taught.get('weights', taught)
        assert set(taught) <= set(own) and len(taught) == 173
        with torch.no_grad():
            for key, value in taught.items():
                own[key].copy_(value.to(own[key]))
        say('goes on from', os.environ['START'], len(taught), 'tensors')
        del taught
    policy.train()
    policy.model.box_to_base = .78
    for p in expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    path = trainer.picture_side(policy)
    apart = {id(p) for p in path}
    main = [p for p in policy.parameters() if p.requires_grad and id(p) not in apart]
    high, low, turn_weight, scenes, stays, ordinary, micro, every, steps = number('RATE', 1e-4), number('LAST', 1e-5), number('TURN', .5), number('SCENES', 8), number('WITH_STAY', 7), number('ORDINARY', 16), number('MICRO', 16), number('EVERY', 500), number('STEPS', 10 ** 9)
    optimizer = torch.optim.AdamW([dict(params=main, times=1.), dict(params=path, times=number('PATH_TIMES', 5.))], lr=high, weight_decay=1e-10)
    if os.environ.get('START') and before_it is not None:
        optimizer.load_state_dict(before_it)
        say('with the optimizer of step', {int(v['step']) for v in optimizer.state.values()})
        del before_it
    average = RunningAverage(policy, number('AVERAGE', 400), 0)
    learned = {k for k, p in policy.named_parameters() if p.requires_grad}
    rng, order, queue, recent, log = np.random.default_rng(number('SEED', 7)), [], {True: [], False: [], 'near': [], 'closing': [], 'fast': [], 'early': [], 'small': [], 'fresh': [], 'push': [], 'mixed': [], 'middle': []}, defaultdict(list), W / f'{name}.jsonl'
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

    def one_of(rows):
        rates = np.array([r['rate'] for r in rows])
        return rows[rng.choice(len(rows), p=rates / rates.sum())]

    def next_scene(kind, pool):
        """The next scene; one whose every turn puts the going down off is passed over three times in four."""
        for _ in range(50):
            scene = next_of(kind, pool)
            if rng.random() < max(r['rate'] for r in scene[1]):
                break
        return scene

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
    middling, middle_of = [r for r in near if r['middling']], defaultdict(list)
    for r in middling:
        middle_of[r['pile']].append(r)
    middle_piles = [own for _, own in sorted(middle_of.items())]  # Drawn by pile, then one of its windows: what is taught by heart are the piles, some had 30 windows, others one.
    near = [r for r in near if r['group'] != 'N turning']  # Rendered for that group alone; the others keep their mix.
    fast = [r for r in near if r['does'] == 'quick']  # Close the jaws or go down in the rows that are carried out.
    early, settled = [r for r in near if r['group'] == 'N early' and r['does'] != 'quick'], [r for r in near if r['group'] != 'N early' and r['does'] != 'quick']  # Right after the decision, the turn still ahead; and later ones.
    closing = [r for r in fast if 0 <= r['first'] < 15]
    say('single windows that close in the rows carried out', len(closing), '| that go down', len(fast) - len(closing))
    fast = [r for r in fast if not 0 <= r['first'] < 15]
    shares, asked_for = W / 'mix_share.json', {}  # {"CLOSINGS": 12, ...} in this file counts from the next step on: to steer a run that is under way.
    count_of = lambda name, usual: int(asked_for.get(name, number(name, usual)))
    say('single windows that turn by 5 to 20 degrees and do not close yet', len(middling), 'on', len({r['pile'] for r in middling}), 'piles | to ask', len(tests.get('middle', [])))
    say('single windows: early', len(early), 'later', len(settled), '| fresh corrections', len(fresh_ones), 'of', len({x['id'] for x in fresh_ones}))
    step, drawn, tally = 0, set(), Counter()
    leave_out = json.loads((W / os.environ['LEAVE_OUT']).read_text()) if os.environ.get('LEAVE_OUT') else {}  # find_stored.py: windows of recordings that are not to be taught.
    say('stored corrections to leave out', sum(len(rows) for own in leave_out.values() for rows in own.values()))
    lists = json.loads((W / 'barred-piles.json').read_text())
    barred, hashed = set(lists['barred']), set(lists['checked'])
    pool = [r for pair in with_stay + only_turns + small for side in pair for r in side] + near + middling
    wrong = Counter('barred' if r['pile'] in barred else 'hash not looked at' for r in pool if r['pile'] in barred or r['pile'] not in hashed)
    say('answers to draw from', len(pool), 'on', len({r['pile'] for r in pool}), 'piles; barred', len(barred), '| not allowed among them:', dict(wrong) or 'none')
    assert not wrong
    assert not {x['pile'] for x in fresh_ones + pushed + side_ones} & barred
    side_piles, side_asked = side_windows.group(side_ones, statistics) if side_ones else ([], [])
    guards.sides = [x for x in side_asked if x['pile'] not in {x['pile'] for x in fresh_ones}]
    queue['side'] = []
    say('sideways windows: taught', sum(map(len, side_piles)), 'on', len(side_piles), 'piles', dict(Counter(x['does'] for own in side_piles for x in own)), '| asked', len(guards.sides), 'on', len({x['pile'] for x in guards.sides}))
    push_taught, push_asked = push_scenes.group(pushed, push_scenes.scenes_of(json.loads(os.environ.get('PUSH_GROUPS', '[]'))), number('ARM', 3.))
    push_to_ask = push_scenes.only_pushes(push_asked)
    is_mixed = lambda own: len({x['sample']['task'] for x in own}) > 1
    several = [own for own in push_taught if is_mixed(own)] if number('MIXED', 0) else []  # Drawn for themselves, or they would crowd out the scenes with nothing but another goal.
    push_alone = [own for own in push_taught if not (several and is_mixed(own))]
    guards.mixed = [own for own in push_asked if is_mixed(own)]
    guards.pushes = [own for own in push_to_ask if own[0]['facts']['source'] != 'push-goals-old'][:40] + [own for own in push_to_ask if own[0]['facts']['source'] == 'push-goals-old'][:30]
    say('of them with several commands: taught', sum(len({x['sample']['task'] for x in own}) > 1 for own in push_taught), 'asked', sum(len({x['sample']['task'] for x in own}) > 1 for own in push_asked))
    say('push scenes with several goals: taught', len(push_taught), 'asked', len(push_asked), '| goals a scene', dict(Counter(map(len, push_taught))), '| rows until the first touch, middle', int(np.median([x['until'] for own in push_taught for x in own])) if push_taught else None)
    masks, with_pixels = None, [x for x in side_ones + fresh_ones if 'patches' in x]
    if masks_wanted and with_pixels:
        masks = mask_part.MaskPart(policy, config, device, trainer, with_pixels, {id(x) for x in side_ones}, {x['pile'] for x in fresh_ones}, torch.load(ROOT / 'outputs' / l.WINNER / 'mask_head.pt', map_location='cpu', weights_only=True), colour, number('SEED', 7))
        say('mask, the old head:', json.dumps(masks.judged()))
        masks.alone(number('HEAD_ALONE', 200), stopped)
        guards.masks = masks
    while True:
        over = share(step) >= 1 or stopped()
        if step % every == 0 and not (DRY and step == 0) or over:
            judge(step)
        if step and step % 1000 == 0 or over:  # To go on from here: the weights themselves, not their average, and the optimizer.
            torch.save(dict(step=step, weights=saved(policy, learned), optimizer=optimizer.state_dict(), start=os.environ.get('START')), out / 'state.part')
            (out / 'state.part').replace(out / 'state.pt')
        if over:
            break
        done = share(step)
        hold = number('HOLD', .4)  # The rate stays high for this share of the time, then falls.
        rate = high * min(1., (step + 1) / 100) if done < hold else low + (high - low) * .5 * (1 + np.cos(np.pi * (done - hold) / (1 - hold)))
        for group in optimizer.param_groups:
            group['lr'] = float(rate * group['times'])
        if not order:
            order, halves = list(rng.permutation(len(units))), [rng.permutation(32) for _ in stored]
        place, name_of, start, offset, k, of = units[order.pop()]
        half = halves[place] if of == 1 else np.array_split(halves[place], of)[k]  # Two batches of corrections share one of ordinary windows.
        chosen = sorted(half[:ordinary].tolist())
        usual = dict(part_of(stored[place]['ordinary'], chosen), images=colour(start + torch.tensor(chosen)))
        corrected = dict(stored[place][name_of], images=colour(start + offset + torch.arange(16)))
        out_of = leave_out.get(files[place].with_suffix('.pt').name, {}).get(name_of, ())
        if out_of:
            keep = [i for i in range(16) if i not in out_of]
            groups_of = corrected['noise_of'].tolist()
            corrected = part_of(corrected, keep)
            corrected['noise_of'] = torch.tensor([next(k for k, j in enumerate(keep) if groups_of[j] == groups_of[i]) for i in keep])  # Those that shared a noise still do.
            tally['stored corrections left out'] += len(out_of)
        if DRY:
            corrected = part_of(corrected, [0, 1])
            corrected['noise_of'] = torch.tensor([0, 1])
        some, noise = [], []
        for k in range(scenes):
            stay, turn = next_scene(True, with_stay) if k < stays or not only_turns else next_scene(False, only_turns)
            two = [one_of(stay), one_of(turn)] if stay else [turn[i] for i in rng.permutation(len(turn))[:2]]
            some += two
            noise += [2 * k, 2 * k]
        for k in range(number('SMALLS', 0) if small else 0):  # Stay and one answer to each side, where there are both.
            stay, turn = next_of('small', small)
            left, right = [r for r in turn if r['need'] < 0], [r for r in turn if r['need'] > 0]
            three = [stay[rng.integers(len(stay))], *(side[rng.integers(len(side))] for side in (left, right) if side)]
            noise += [len(some)] * len(three)
            some += three
        if step % 20 == 0:
            now_asked = json.loads(shares.read_text()) if shares.exists() else {}
            if now_asked != asked_for:
                asked_for = now_asked
                say('step', step, 'shares now', asked_for)
        for kind, pool_of, count in (('closing', closing, count_of('CLOSINGS', 0)), ('fast', fast, count_of('FASTS', 0)), ('near', settled, count_of('NEARS', 0)), ('early', early, count_of('EARLYS', 0)), ('middle', middle_piles, count_of('MIDDLES', 0))):
            for k in range(count if pool_of else 0):
                one = next_of(kind, pool_of)
                some.append(one[rng.integers(len(one))] if kind == 'middle' else one)
                noise.append(len(noise))
        made = [turn_sample(r, statistics) for r in some]
        for r in some:  # Asked at every draw itself, not of a list: nothing held out, reserved or judged on is ever taught, and nothing whose pile's hash wasn't looked at.
            assert r['pile'] not in barred and r['pile'] in hashed and 'EVALUATION' not in r['scene'] and not r['group'].startswith('V'), ('must not be taught', r['pile'], r['scene'])
        drawn.update(r['pile'] for r in some)
        tally.update(f"{'single' if r['group'][0] == 'N' else 'scene'}, {'closes in rows 0-14' if 0 <= r['first'] < 15 else r['does']}" for r in some)
        size_of = [abs(np.degrees(r['wanted'][-1, 4] - r['applied'][4])) for r in some]
        tally['turn rows up to 2 degrees'] += sum(x <= 2 for x in size_of)
        tally['turn rows of 5 to 20 degrees'] += sum(5 < x <= 20 for x in size_of)
        tally['listed or waiting, at a quarter'] += sum(r.get('rate', 1.) < 1 for r in some)
        if number('PAST', 0.):  # In play the arm wobbles a little where it stands; in the scenes it doesn't. The same for all answers of a scene; the present row, from which the plan starts, stays.
            for first_of in sorted(set(noise)):
                still, shake = rng.random() < .2, rng.normal(size=(2, 3, 6)) * np.array([.3, .7, .7, .6, .6, 1.5]) * number('PAST', 0.)
                for i in [i for i, own in enumerate(noise) if own == first_of]:
                    for key, k, spread in (('history_state', 0, statistics['state_std']), ('history_action', 1, statistics['action_std'])):
                        past = np.array(made[i][key], np.float32)
                        past[:-1] = past[-1] if still else past[:-1] + shake[k] * (1, 1.5)[k] / np.asarray(spread)
                        made[i][key] = past
        scene = default_collate(made)
        scene.update(images=colour(scene.pop('number')), noise_of=torch.tensor(noise))
        torch.manual_seed(step + number('SEED', 7) * 10 ** 6)
        if device == 'mps':
            torch.mps.manual_seed(step + number('SEED', 7) * 10 ** 6)
        optimizer.zero_grad(set_to_none=True)
        new_ones, parts = [], [('ordinary', usual, 1.), ('corrections', corrected, .5), ('turn', scene, turn_weight)]
        if fresh_ones and number('FRESHES', 8):
            own = []
            while len(own) < number('FRESHES', 8):
                x = next_of('fresh', fresh_ones)
                if rng.random() < x['rate']:
                    own.append(x)
            new_ones += own
            assert not {x['pile'] for x in own} & barred
            parts.append(('fresh', dict(default_collate([x['sample'] for x in own]), images=colour(torch.tensor([x['number'] for x in own])), noise_of=torch.arange(len(own))), number('FRESH_WEIGHT', .25)))
        if side_piles and count_of('SIDES', 0):  # A pile, then one of its windows. Each window counts as much as one of the fresh corrections.
            own = [one[rng.integers(len(one))] for one in (next_of('side', side_piles) for _ in range(count_of('SIDES', 0)))]
            assert not {x['pile'] for x in own} & barred and not any(push_scenes.held(x['pile']) for x in own)
            tally.update('side, closes in rows 0-14' if 0 <= x['first'] < 15 else f"side, {x['does']}" for x in own)
            parts.append(('side', dict(default_collate([x['sample'] for x in own]), images=colour(torch.tensor([x['number'] for x in own])), noise_of=torch.arange(len(own))), number('FRESH_WEIGHT', .25) * len(own) / 10))
        if push_taught and count_of('PUSHES', 3) + count_of('MIXED', 0):
            own, noise = [], []
            for kind in ['push'] * (count_of('PUSHES', 3) if push_alone else 0) + ['mixed'] * (count_of('MIXED', 0) if several else 0):
                three = push_scenes.draw(next_of(kind, dict(push=push_alone, mixed=several)[kind]), rng)
                noise += [len(own)] * len(three)
                own += three
                tally['scenes with several commands'] += len({x['sample']['task'] for x in three}) > 1
            new_ones += own
            assert not {x['pile'] for x in own} & barred and not any(push_scenes.held(x['pile']) for x in own)
            parts.append(('push', dict(default_collate([x['sample'] for x in own]), images=colour(torch.tensor([x['number'] for x in own])), noise_of=torch.tensor(noise), noisy=torch.full((len(own),), .75), arm_weight=torch.from_numpy(np.stack([x['arm_weight'] for x in own]))), number('PUSH_WEIGHT', .3)))
        for x in new_ones:
            if x['sample']['task'] == 'push':
                tally['new push windows'] += 1
                tally['new push windows before the first stroke'] += bool(x.get('before_stroke'))
        tally['stored push corrections'] += sum(task == 'push' for task in corrected['task'])
        for kind, batch, weight in parts:
            tally[f'windows, {kind}'] += len(batch['task'])
            losses, _, _ = trainer.supervised_batch_losses(policy, batch, config, device, 'blind', False, 1., 1., 1., .1, micro_batch_size=micro, accumulate_gradients=True, loss_scale=weight, depth=(.02, .8))
            recent[kind].append(float(losses['action_loss']))
        if masks and count_of('MASKS', 0):  # The plan and the mask of the same windows. How much of the mask's gradient goes on into the action part is measured against all that is there already.
            rows = masks.draw(count_of('MASKS', 0))
            assert not {x['pile'] for x in rows} & barred and not any(push_scenes.held(x['pile']) for x in rows)
            weight = number('FRESH_WEIGHT', .25) * len(rows) / 10
            if step in (0, 1, 2) or step % 250 == 0:
                masks.measure_share(rows, weight)
            masks.training.zero_grad()
            losses = masks.pass_of(rows, weight, to_base=masks.to_base * min(1., (step + 1) / 100), noisy=.75)
            recent['mask windows'].append(float(losses['action_loss']))
            recent['mask'].append(float(losses['mask_loss']))
            tally['mask windows, partly covered'] += sum(x['pixels'] >= mask_part.LEAST and x['fill'] < mask_part.COVERED for x in rows)
            tally['mask windows'] += len(rows)
            masks.step(rate / high)
        size = float(torch.nn.utils.clip_grad_norm_([*main, *path], 10))
        if not np.isfinite(size):
            raise SystemExit('not finite')
        optimizer.step()
        average.update()
        step += 1
        if step in (5, 100) or step % every == 0:
            say('drawn a step, over', step, 'steps:', {k: round(v / step, 2) for k, v in sorted(tally.items())})
        if step in (20, 100):
            say('step', step, round((time.time() - begin) / step, 2), 's each so far', '| memory', round(torch.mps.driver_allocated_memory() / 1e9, 1) if device == 'mps' else '', 'GB')
    winner, new = ROOT / 'outputs' / l.WINNER, out / 'training/averaged'
    write_model(torch.load(out / 'kept' / f'{step:06d}.pt', weights_only=True), new)
    if masks:  # The head beside the model as it is now, in place of the winner's copy.
        (new / 'mask_head.pt').unlink()
        torch.save({k: v.detach().cpu() for k, v in masks.head.state_dict().items()}, new / 'mask_head.pt')
        torch.save(masks.training.state(), out / 'mask-state.pt')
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
