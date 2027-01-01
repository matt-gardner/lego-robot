"""The scenes, single windows and push scenes of turn-mix-7 as a pool the RL run's lessons draw from, and the panel that watches turning and closing after every update.
usage: rl_mix.py prepare                         -> mix-live/{rows.pkl,images.npy}: the same files, filters and piles as fast_mix2.py, pictures as they were rendered (each window once)
       rl_mix.py panel NAME=WEIGHTS ...          -> the panel for weights below outputs, a JSON line each
Shares a step as turn-mix-7: 7 + 1 scenes of two, 4 small ones of three, 5 closing, 4 fast, 2 later, 4 early, 6 middle, 3 push scenes. CPU for prepare."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import queue
import sys
import threading
import time

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
import torch
from torch.utils.data import default_collate

import push_scenes
import quick
import tilt
from so101.trajectory_data import decode_actions, decode_joints, encode_actions, encode_joints

POOL = W / os.environ.get('MIX_POOL', 'mix-live')
COUNTS = dict(SCENES=8, WITH_STAY=7, SMALLS=4, CLOSINGS=5, FASTS=4, NEARS=2, EARLYS=4, MIDDLES=6, PUSHES=3)
WEIGHTS = json.loads(os.environ['MIX_WEIGHTS']) if os.environ.get('MIX_WEIGHTS') else dict(ordinary=1., corrections=.8, turn=.5, push=.3)  # turn-mix-7: ordinary 1, stored corrections .5 and fresh ones .3, turned scenes .5, pushes .3.
assert set(WEIGHTS) == {'ordinary', 'corrections', 'turn', 'push'}
number = lambda name, usual: type(usual)(os.environ.get(name, usual))
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def prepare():
    import fast_mix2 as f
    with_stay, only_turns, tests, near, small = f.turn_rows()
    lists = json.loads((W / 'barred-piles.json').read_text())
    barred, hashed = set(lists['barred']), set(lists['checked'])
    middling, middle_of = [r for r in near if r['middling']], defaultdict(list)
    for r in middling:
        middle_of[r['pile']].append(r)
    middle = [own for _, own in sorted(middle_of.items())]
    near = [r for r in near if r['group'] != 'N turning']
    quick_ones = [r for r in near if r['does'] == 'quick']
    pushed = [x for file in os.environ['PUSH'].split() for x in torch.load(file, weights_only=False)]
    push_taught, _ = push_scenes.group(pushed, push_scenes.scenes_of(json.loads(os.environ['PUSH_GROUPS'])), 3.)
    pools = dict(with_stay=with_stay, only_turns=only_turns, small=small, middle=middle, closing=[r for r in quick_ones if 0 <= r['first'] < 15], fast=[r for r in quick_ones if not 0 <= r['first'] < 15],
                 early=[r for r in near if r['group'] == 'N early' and r['does'] != 'quick'], near=[r for r in near if r['group'] != 'N early' and r['does'] != 'quick'], push=push_taught)
    taught = {id(r): r for name in ('with_stay', 'only_turns', 'small') for pair in pools[name] for side in pair for r in side}
    taught.update({id(r): r for name in ('closing', 'fast', 'early', 'near') for r in pools[name]}, **{})
    taught.update({id(r): r for own in middle for r in own})
    wrong = [r['pile'] for r in taught.values() if r['pile'] in barred or r['pile'] not in hashed or 'EVALUATION' in r['scene'] or r['group'].startswith('V')]
    assert not wrong, ('not allowed', sorted(set(wrong))[:5])
    assert not any(x['pile'] in barred or push_scenes.held(x['pile']) for own in push_taught for x in own)
    asked = {name: [own[0] for own in tests.get(name, [])] for name in ('single', 'middle')}
    every = list(taught.values()) + [x for own in push_taught for x in own] + [r for own in asked.values() for r in own]
    every = list({id(r): r for r in every}.values())
    POOL.mkdir(exist_ok=True)
    pictures = np.lib.format.open_memmap(POOL / 'images.part.npy', 'w+', np.uint8, (len(every), 1, 3, 240, 320))
    for i, r in enumerate(every):
        pictures[i] = np.asarray(r['sample'].pop('images')).reshape(1, 3, 240, 320)
        r['number'] = i
        r.pop('answer', None)
    pictures.flush()
    del pictures
    (POOL / 'images.part.npy').replace(POOL / 'images.npy')
    (POOL / 'rows.pkl').write_bytes(pickle.dumps(dict(pools=pools, asked=asked)))
    say('POOL READY', len(every), 'pictures', {k: len(v) for k, v in pools.items()}, '| asked', {k: len(v) for k, v in asked.items()}, '| piles taught', len({r['pile'] for r in taught.values()}), '| barred among them 0')


def part_of(batch, chosen):
    pick = lambda v: v[chosen] if isinstance(v, torch.Tensor) else [v[i] for i in chosen]
    return {k: [pick(column) for column in v] if k == 'roles' else pick(v) for k, v in batch.items()}


class Mix:
    def __init__(self, statistics, seed, live=0):
        """``live``: this many processes render the turned windows anew, with the told piece's pixels, while attempts are played; the few whose recording is in no set keep their stored picture. 0: all stored."""
        found = pickle.loads((POOL / 'rows.pkl').read_bytes())
        self.pools, self.asked, self.pictures = found['pools'], found['asked'], np.load(POOL / 'images.npy', mmap_mode='r')
        self.statistics, self.rng, self.queue, self.measure, self.tally, self.steps = statistics, np.random.default_rng([seed, 77]), defaultdict(list), quick.Quick(), Counter(), 0
        import fast_mix2
        self.sample = fast_mix2.turn_sample
        lists = json.loads((W / 'barred-piles.json').read_text())
        self.barred, self.draw_rng = set(lists['barred']), np.random.default_rng([seed, 78])

        def piles(item):
            """Of a window, or of a scene of whatever form."""
            if isinstance(item, dict):
                return {item['pile']} if 'pile' in item else set().union(*map(piles, item.values()))
            return set().union(*map(piles, item)) if isinstance(item, (list, tuple)) else set()
        before = {kind: len(own) for kind, own in self.pools.items()}
        self.pools = {kind: [item for item in own if not piles(item) & self.barred] for kind, own in self.pools.items()}  # A pile may have been barred after the pool was made (pile_0305, Dec 31).
        print('turned scenes and pushes on barred piles taken out:', {kind: n - len(self.pools[kind]) for kind, n in before.items() if n != len(self.pools[kind])}, 'of', before, flush=True)
        self.upright = number('UPRIGHT_TURNED', number('UPRIGHT', 1.))  # The share of upright single windows that stay when drawn; the others give way to the next, so tilted ones come more often.
        for kind in ('closing', 'fast', 'middle') if self.upright < 1 else ():
            for r in (r for one in self.pools[kind] for r in (one if kind == 'middle' else [one])):
                r['tilt'] = tilt.of(r['wanted'][-1])
        self.live, self.over = None, False
        if live:
            import turns_live
            self.keys, self.live = {int(n): key for n, key in json.loads((POOL / 'keys.json').read_text()).items()}, turns_live.batches(statistics, live)
            self.ready = queue.Queue(maxsize=number('TURNS_AHEAD', 22))
            self.filler = threading.Thread(target=self.fill, daemon=True)
            self.filler.start()

    def fill(self):
        try:
            while not self.over:
                some, noise = self.choose()
                shown = [i for i, r in enumerate(some) if r['number'] in self.keys]
                packets = dict(zip(shown, self.live.packets([self.keys[some[i]['number']] for i in shown])))
                made = some, noise, {i: (packet['sample']['images'], packet['sample']['target_mask']) for i, packet in packets.items()}
                while not self.over:
                    try:
                        self.ready.put(made, timeout=1)
                        break
                    except queue.Full:
                        pass
        except Exception as error:
            self.ready.put(error)

    def close(self):
        if self.live:
            self.over = True
            self.filler.join(60)
            self.live.close()

    def next_of(self, kind):
        if not self.queue[kind]:
            self.queue[kind] = list((self.rng if kind == 'push' else self.draw_rng).permutation(len(self.pools[kind])))
        return self.pools[kind][self.queue[kind].pop()]

    def next_scene(self, kind):
        for _ in range(50):
            scene = self.next_of(kind)
            if self.draw_rng.random() < max(r['rate'] for r in scene[1]):
                break
        return scene

    def one_of(self, rows):
        rates = np.array([r['rate'] for r in rows])
        return rows[self.draw_rng.choice(len(rows), p=rates / rates.sum())]

    def images(self, rows):
        return torch.from_numpy(np.stack([self.pictures[r['number']] for r in rows])).float().div_(255)

    def choose(self):
        rng, some, noise = self.draw_rng, [], []
        for k in range(number('SCENES', COUNTS['SCENES'])):
            stay, turn = self.next_scene('with_stay') if k < number('WITH_STAY', COUNTS['WITH_STAY']) or not self.pools['only_turns'] else self.next_scene('only_turns')
            some += [self.one_of(stay), self.one_of(turn)] if stay else [turn[i] for i in rng.permutation(len(turn))[:2]]
            noise += [2 * k, 2 * k]
        for k in range(number('SMALLS', COUNTS['SMALLS'])):
            stay, turn = self.next_of('small')
            left, right = [r for r in turn if r['need'] < 0], [r for r in turn if r['need'] > 0]
            three = [stay[rng.integers(len(stay))], *(side[rng.integers(len(side))] for side in (left, right) if side)]
            noise += [len(some)] * len(three)
            some += three
        for kind, name in (('closing', 'CLOSINGS'), ('fast', 'FASTS'), ('near', 'NEARS'), ('early', 'EARLYS'), ('middle', 'MIDDLES')):
            for _ in range(number(name, COUNTS[name])):
                for _ in range(8):
                    one = self.next_of(kind)
                    one = one[rng.integers(len(one))] if kind == 'middle' else one
                    if one.get('tilt', 90) >= 10 or rng.random() < self.upright:
                        break
                some.append(one)
                noise.append(len(noise))
        assert not {r['pile'] for r in some} & self.barred
        return some, noise

    def turned(self):
        """The turned scenes and single windows of a step, as one or two batches: those rendered now with their masks, and those with a stored picture."""
        shown = {}
        if self.live:
            made = self.ready.get(timeout=900)
            if isinstance(made, Exception):
                raise made
            some, noise, shown = made
        else:
            some, noise = self.choose()
        self.tally.update(f"{'single' if r['group'][0] == 'N' else 'scene'}, {'closes in rows 0-14' if 0 <= r['first'] < 15 else r['does']}" for r in some)
        size = [abs(np.degrees(r['wanted'][-1, 4] - r['applied'][4])) for r in some]
        self.tally['turns by 5 to 20 degrees'] += sum(5 < x <= 20 for x in size)
        self.tally['windows, turn'] += len(some)
        self.tally['turned singles, tilted over 10'] += sum(r.get('tilt', 0) >= 10 for r in some)
        self.tally['windows, turn, rendered now'] += len(shown)
        found = []
        for own in (sorted(shown), [i for i in range(len(some)) if i not in shown]):
            if not own:
                continue
            batch = default_collate([{k: v for k, v in self.sample(some[i], self.statistics).items() if k != 'number'} for i in own])
            batch['noise_of'] = torch.tensor([next(k for k, j in enumerate(own) if noise[j] == noise[i]) for i in own])
            batch['images'] = torch.stack([torch.as_tensor(shown[i][0]) for i in own]).reshape(-1, 1, 3, 240, 320).float().div_(255) if own[0] in shown else self.images([some[i] for i in own])
            if own[0] in shown:
                batch['target_mask'] = torch.stack([torch.as_tensor(shown[i][1]) for i in own])
            found.append((len(own) / len(some), batch))
        return found

    def pushes(self):
        own, noise = [], []
        for _ in range(number('PUSHES', COUNTS['PUSHES'])):
            three = push_scenes.draw(self.next_of('push'), self.rng)
            noise += [len(own)] * len(three)
            own += three
        assert not {x['pile'] for x in own} & self.barred
        self.tally['windows, push'] += len(own)
        return dict(default_collate([x['sample'] for x in own]), images=self.images(own), noise_of=torch.tensor(noise), noisy=torch.full((len(own),), .75), arm_weight=torch.from_numpy(np.stack([x['arm_weight'] for x in own])))

    def without_waiting(self, batch):
        """A live batch of corrections without the grasp windows in which nothing happens in the rows carried out: they teach to put closing off."""
        s = self.statistics
        lasts = np.asarray(batch['history_action'])[:, -1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])
        plans = np.stack([decode_actions(np.asarray(a, np.float32)[..., :6], last.astype(np.float32), s) for a, last in zip(batch['actions'], lasts)])
        does = quick.kind(*self.measure(quick.radians(plans), quick.radians(lasts)))
        keep = [i for i, d in enumerate(does) if not (d == 'waits' and batch['task'][i] == 'grasp')]
        self.tally.update(f'corrections, {task} {d}' for d, task in zip(does, batch['task']) if task == 'grasp')
        self.tally['corrections left out, waiting'] += len(does) - len(keep)
        self.tally['windows, corrections'] += len(keep)
        noise = batch['noise_of'].tolist()
        batch = part_of(batch, keep)
        batch['noise_of'] = torch.tensor([next(k for k, j in enumerate(keep) if noise[j] == noise[i]) for i in keep])
        return batch

    def panel(self, decide):
        """``decide(samples, seeds)`` as BatchPolicy: does it close where the planner closes in the rows carried out, not too early elsewhere, and turn a hand that is nearly right? Piles never taught, two draws of noise each."""
        s, began, out = self.statistics, time.time(), {}
        for name, rows in self.asked.items():
            plans = []
            for low in range(0, len(rows), 16):
                some = rows[low:low + 16]
                samples = [dict(r['sample'], images=np.array(self.pictures[r['number']]), actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool), entity_camera_position=np.zeros((4, 3), np.float32), task='grasp') for r in some]
                draws = []
                for d in range(2):
                    chunks = decide(samples, [int(hashlib.sha256(f"{r['id']}/{r.get('tick', r['first'])}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]
                    draws.append([decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32), s), r['limits']) for r, c in zip(some, chunks)])
                plans += list(zip(*draws))
            plans, orders = np.array(plans), np.array([r['applied'] for r in rows])  # [state, noise, row, joint]
            theirs, turn = np.degrees([r['wanted'][-1, 4] - r['applied'][4] for r in rows]), np.degrees(plans[:, :, -1, 4] - orders[:, None, 4]).mean(1)
            if name == 'single':
                does = [self.measure(plans[:, d], orders) for d in range(2)]
                soon, planner = np.mean([(own[0] >= 0) & (own[0] < 15) for own in does], 0), np.array([r['first'] for r in rows])
                waits = np.mean([quick.kind(*own) == 'waits' for own in does], 0)
                true, still = (planner >= 0) & (planner < 15), planner >= 30
                lean = np.array([tilt.of(r['wanted'][min(max(r['first'], 0), 49)]) for r in rows])
                out['on_time_by_tilt'] = {f'{low}-{high}': [round(float(soon[own].mean()), 3) if own.any() else None, int(own.sum())] for low, high in tilt.BANDS for own in [true & (lean >= low) & (lean < high)]}  # Few states above 10 degrees.
                out.update(closes_on_time=round(float(soon[true].mean()), 3), of=int(true.sum()), closes_too_early=round(float(soon[still].mean()), 3), waits_where_the_planner_closes=round(float(waits[true].mean()), 3), waits_elsewhere=round(float(waits[still].mean()), 3))
            else:
                near = np.array([bool(r['middling']) for r in rows])
                out.update(turn_share=round(float(np.dot(turn[near], theirs[near]) / np.dot(theirs[near], theirs[near])), 3), turns_right_way=round(float((turn[near] * theirs[near] > 0).mean()), 3), hardly_turns=round(float((np.abs(turn[near]) < 2).mean()), 3), turns_of=int(near.sum()), right_hands_turned_over_5=round(float((np.abs(turn[~near]) > 5).mean()), 3))
        if os.environ.get('PUSH_PANEL') == '1':  # Is the push done? Another stroke, or home (Dec 30).
            import push_panel
            out['push'] = push_panel.panel(decide, s)
        return dict(out, took_s=round(time.time() - began, 1))


def panel(words):
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    for name, weights in (word.split('=') for word in words):
        loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
        loaded[0].float().eval()
        with torch.no_grad():
            say(name, json.dumps(Mix(loaded[2], 1).panel(BatchPolicy(loaded, sizes=(16,)).decide)))
        del loaded
        torch.mps.empty_cache()


if __name__ == '__main__':
    prepare() if sys.argv[1] == 'prepare' else panel(sys.argv[2:])
