"""The draw of corrections as the lessons use it: the usual one, but none of the newest far more often than the others, and tilted grasps more often. For rl_sft.py; draw_shares_rl.py counts with the same."""
from collections import Counter
import os

import numpy as np

import homes
import tilt

NEWEST = ('rl1', 'rl1-own', 'rl1-rest', 'rl1-down', 'rl1-tilt', 'rl1-short')


class Draw:
    def __init__(self, draw, snapshot, seed, upright=1., tally=None):
        """``upright``: the share of drawn grasps with a hand less than 10 degrees off vertical that stay (Matt, Dec 30: tilted grasps are weak); the others give their place to the next grasp drawn, so the commands keep their shares."""
        self.draw, self.snapshot, self.upright, self.rng = draw, snapshot, upright, np.random.default_rng([seed, 79])
        self.tilts, self.tally, self.often, self.most, self.batches = tilt.read(), Counter() if tally is None else tally, Counter(), Counter(), 0
        self.recordings, self.corrections = (snapshot.view.report[key] for key in ('recordings', 'corrections'))
        self.paired = Counter()
        self.homeward = float(os.environ.get('HOMEWARD', 1))  # Share of the windows on the last way home after a push that stay (Dec 30: a success ends the try, and the hand goes home too early). 1: as before.
        # Over 1: that many times as often as other pushes, whose windows give up their places. Counted Dec 30 with rl38: hand 12+ cm away and piece at the goal .07 a step at .25, .28 at 1; piece 8-25 mm short .6. The model had learned to come back whatever the distance.
        self.homes = homes.read() if self.homeward != 1 else {}
        self.pushes = float(os.environ.get('PUSH_SHARE', 0))  # Share of the windows that are pushes, at least (.33 from the block after the RL test on); the other commands give up windows for them alike. 0: as drawn, about .24.
        self.usual = 7.5 / 32  # Pushes in the draw as it is.
        self.pairs = int(os.environ.get('PAIRS', 0))  # Pairs a step from one recording (pairs.py), hand gone and leaving: piece short, piece done. They take the places of other pushes.
        if self.pairs:
            import pairs
            self.pairs_of = pairs.read(snapshot.view.root.parents[2].name)
            assert all(key in snapshot.data for own in self.pairs_of.values() for one in own for key in one)
        self.acts, self.acted, self.later = {c: n for c, n in (('grasp', int(os.environ.get('ACT_NOW', 0))), ('place', int(os.environ.get('ACT_NOW_PLACE', 0)))) if n}, Counter(), frozenset()
        if self.acts:
            import stand_keys
            self.stand = stand_keys.read(snapshot.view.root.parents[2].name)
            assert all(key in snapshot.data for own in self.stand['now'].values() for keys in own.values() for key in keys)
            if moves := int(os.environ.get('MOVE_FIRST', 0)):  # The same stands where the hand is a little wrong: a small shift first, then it closes (Dec 31).
                self.acts['grasp, moves first'], self.stand['now']['grasp, moves first'] = moves, self.stand['move']
            for command in ('grasp', 'place'):  # Robot moved, any start pose, open table: as on Matt's page (21f1f7ff, Dec 31).
                if share := int(os.environ.get(f'ELSEWHERE_{command.upper()}', 0)):
                    self.acts[f'{command}, elsewhere'], self.stand['now'][f'{command}, elsewhere'] = share, self.stand['elsewhere'][command]
            self.later = frozenset(self.stand['later'])  # Stands, and only later acts: every second one gives its place.
        self.wrong, self.wrong_drawn, self.wrong_of = int(os.environ.get('WRONG', 0)), Counter(), {}  # Windows a step from states in which the model itself was wrong (mined hands and its own plays, Dec 31): wrong_keys.py.
        if self.wrong:
            import json
            from pathlib import Path
            kept = json.loads((Path(__file__).parent / 'wrong-keys.json').read_text())
            assert kept['set'] == snapshot.view.root.parents[2].name, ('wrong-keys.json is for', kept['set'])
            self.wrong_twice = frozenset(kept.get('double', ()))
            self.wrong_of = kept['keys']  # {command: {recording: [windows from the state on, in order]}}
            assert all(key in snapshot.data for own in self.wrong_of.values() for keys in own.values() for key in keys)
        self.stay_put, self.stays = float(os.environ.get('DONE_STAYS', 1)), frozenset()  # Share that stays of the windows of recordings in which the hand almost only stands because all is done (05e6eddd's list, Dec 31).
        if self.stay_put < 1:
            from pathlib import Path
            self.stays = frozenset(line.split()[0] for line in (Path(os.environ['LEGO_PLANNER']) / 'results/content-audit/done-and-stay-examples.txt').read_text().splitlines() if line.strip())
        self.gives_way = int(os.environ.get('DOWN_GIVES', 0)) # Places a step that upright grasps on the way down give to pushes (coordinator, Dec 30 18:1xZ); none that closes or begins to close, none tilted 10 degrees or more.
        self.down, self.measure = {}, None
        # A pile that became a test pile after its recordings were built into the set (pile_0305, Dec 31): none of them is drawn any more.
        from pathlib import Path as _Path
        added = {line.split('/')[0] for line in (_Path(__file__).parent / 'untaught-test-piles.txt').read_text().splitlines() if line.strip()}
        self.shut = {rid for rid, row in self.recordings.items() if row['trajectory'].split('/')[0] in added}
        free = lambda key: snapshot.segments[snapshot.data[key][2]][0]['recording_id'] not in self.shut
        if self.pairs:
            self.pairs_of = {name: own for name, own in self.pairs_of.items() if all(free(key) for one in own for key in one)}
        if self.acts:
            self.stand = dict(self.stand, now={kind: {rid: keys for rid, keys in own.items() if rid not in self.shut} for kind, own in self.stand['now'].items()}, hover={rid: keys for rid, keys in self.stand.get('hover', {}).items() if rid not in self.shut})
        self.wrong_of = {command: {rid: keys for rid, keys in own.items() if rid not in self.shut} for command, own in self.wrong_of.items()}
        print('test piles taken out of the draw:', sorted(added), len(self.shut), 'recordings', flush=True)

    def on_the_way_home(self, key, rid):
        first = self.homes.get(self.recordings[rid]['trajectory'])
        return first is not None and int(key.rsplit(':', 1)[1]) >= first

    def only_down(self, key, rid):
        """Within the rows carried out the hand goes down 6 mm or more and the jaws neither close nor begin to: the rest of quick.kind's 'quick'."""
        if key not in self.down:
            if self.measure is None:
                import quick
                self.measure = quick.Quick()
            t = self.snapshot.view.trajectory(self.recordings[rid]['trajectory'])
            told, tick = np.asarray(t['requested_joint_targets_rad']), int(t.observation_ticks[int(key.rsplit(':', 1)[1])])
            rows = told[np.minimum(np.round(tick + np.arange(50) / 30 / .002).astype(int), len(told) - 1)]
            first, _, drop, _ = self.measure(rows[None], told[None, max(tick - 1, 0)])
            self.down[key] = bool(first[0] >= 15 and drop[0] >= 6)
        return self.down[key]

    def tilted(self, rid):
        return self.recordings[rid]['command'] == 'grasp' and (self.tilts.get(self.recordings[rid]['trajectory']) or 0) >= 10

    def __call__(self, count):
        """None of the newest corrections comes more often than about once in 42 batches (coordinator, Dec 29): a moment with two or three recordings would show them twelve times. Others are drawn in their place."""
        found, most, wanted, coins, gives = [], 2 + self.batches / 42, Counter(), {}, {}  # wanted: windows of each command still missing, as the first draw had them.
        self.batches += 1
        others, gave = {}, 0  # As coins, for pushes: answers to one state stay or go together.
        if self.pairs:
            names = sorted(self.pairs_of)
            least = sorted(self.rng.permutation(len(names)), key=lambda i: self.paired[names[i]])  # Those that had the fewest turns, in a new order each time.
            near = [i for i in least if names[i].startswith('near:')]  # Hand still at the piece (Dec 31): one of the pairs of a step, but each at most about once in 42 steps.
            one = []
            for word in ('-aside-', '-short-'):  # Two directions apart from short/reached (Dec 31): aside_panel.py shows no gain there, and mixed they had one turn in six. Hand-gone pairs take what is left of the places.
                own = [i for i in near if word in names[i]]
                chosen = own[:1] if self.pairs > 1 and len(one) < self.pairs and own and self.rng.random() < len(own) / 42 else []
                self.tally[f'pairs, hand still at the piece, {word[1:-1]}'] += len(chosen)
                one += chosen
            self.tally['pairs, hand still at the piece'] += len(one)
            least = one + [i for i in least if not names[i].startswith('near:')][:self.pairs - len(one)]
            for i in least:
                own = self.pairs_of[names[i]]
                short, *done = own[self.rng.integers(len(own))]
                self.paired[names[i]] += 1
                found += [short, done[self.rng.integers(len(done))]]
            wanted['push'] -= len(found)
            self.tally['pairs, short and done'] += len(found) // 2
        if self.wrong:
            parts = {command: float(part) for command, part in (word.split('=') for word in os.environ.get('WRONG_PARTS', 'grasp=.6,place=.25,push=.15').split(','))}
            for command, part in parts.items():
                own = self.wrong_of.get(command, {})
                many = min(int(self.wrong * part + self.rng.random()), int(len(own) / float(os.environ.get('WRONG_EACH', 80)) + self.rng.random()))  # At 80 each state at most about 8 times in 640 steps: other states teach more than the same again.
                for rid in sorted(self.rng.permutation(sorted(own)), key=lambda rid: self.wrong_drawn[rid] / (2 if rid in self.wrong_twice else 1))[:many]:
                    self.wrong_drawn[rid] += 1
                    keys = own[rid]
                    keys = keys[:6] if self.rng.random() < .6 else keys  # Mostly the state itself, sometimes on the way to the grasp.
                    found.append(keys[self.rng.integers(len(keys))])
                    wanted[command] -= 1
                    self.tally[f'the model was wrong here, {command}'] += 1
        if self.acts:  # The hand stands at the piece and the right answer shuts the jaws or goes down at once (Dec 31): without this .13 a step for places, and Matt's tries hover there. In the places of the same command.
            for command, share in self.acts.items():
                own = self.stand['now'][command]
                names = sorted(own)
                order = sorted(self.rng.permutation(len(names)), key=lambda i: self.acted[names[i]])
                many = min(share, len(names) // (30 if 'elsewhere' in command else 60))
                hover = self.stand.get('hover', {}) if command == 'grasp, moves first' else {}
                if many and hover and self.rng.random() < len(hover) / 42:  # One of them is the beginning of a correction made from a hover, each at most about once in 42 steps.
                    many -= 1
                    chosen = min(self.rng.permutation(sorted(hover)), key=lambda rid: self.acted['hover ' + rid])
                    self.acted['hover ' + chosen] += 1
                    found.append(hover[chosen][self.rng.integers(len(hover[chosen]))])
                    wanted['grasp'] -= 1
                    self.tally['stands at the piece, made from a hover'] += 1
                leaning = [i for i in order if self.tilted(names[i])][:int(many * .4 + self.rng.random())]  # Tilted grasps keep their weight (Matt, Dec 30).
                for i in leaning + [i for i in order if i not in leaning][:many - len(leaning)]:
                    self.acted[names[i]] += 1
                    found.append(own[names[i]][self.rng.integers(len(own[names[i]]))])
                    wanted[command.split(',')[0]] -= 1
                    self.tally[f'stands at the piece, act now, {command}' if 'elsewhere' not in command else command] += 1
        for turn in range(8):
            for key in self.draw(count):
                rid = self.snapshot.segments[self.snapshot.data[key][2]][0]['recording_id']
                name, command = self.corrections[rid].get('newest'), self.recordings[rid]['command']
                name = name if name in NEWEST else 'older'
                if len(found) == count or rid in self.shut:
                    continue
                if turn == 0 and self.pushes > self.usual and command != 'push' and gives.setdefault(self.corrections[rid]['attempt'], self.rng.random()) < (self.pushes - self.usual) / (1 - self.usual):
                    wanted['push'] += 1
                    continue
                wanted[command] += turn == 0
                if turn == 0 and gave < self.gives_way and command == 'grasp' and not self.tilted(rid) and self.only_down(key, rid) and self.rng.random() < .7:
                    wanted['grasp'] -= 1
                    wanted['push'] += 1
                    gave += 1
                    self.tally['grasps on the way down that gave way'] += 1
                    continue
                if turn < 7 and wanted[command] < 1:
                    continue
                if turn < 7 and key in self.later and self.rng.random() < .5:
                    continue
                if turn < 7 and self.often[rid] >= (most if name != 'older' else 4 + self.batches / 25):  # A few older ones came 15 times in 100 steps.
                    continue
                if turn < 7:
                    coin = coins.setdefault(self.corrections[rid]['attempt'], self.rng.random())  # Answers to one state stay or go together.
                    if command == 'grasp' and coin >= self.upright and not self.tilted(rid):
                        continue
                if turn < 7 and self.stays and self.recordings[rid]['trajectory'] in self.stays and self.rng.random() >= self.stay_put:
                    continue
                if turn < 7 and self.homeward < 1 and self.on_the_way_home(key, rid) and self.rng.random() >= self.homeward:
                    continue
                if turn < 7 and self.homeward > 1 and command == 'push' and not self.on_the_way_home(key, rid) and others.setdefault(self.corrections[rid]['attempt'], self.rng.random()) >= 1 / self.homeward:
                    continue
                found.append(key)
                wanted[command] -= 1
                self.tally[f'corrections from {name}'] += 1
                self.tally['corrections, grasps'] += command == 'grasp'
                self.tally['corrections, grasps tilted over 10'] += self.tilted(rid)
                self.often[rid] += 1
                if name != 'older':
                    self.most[rid] += 1
            if len(found) == count:
                break
        return found
