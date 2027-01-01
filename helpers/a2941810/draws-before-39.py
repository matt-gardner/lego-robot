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
        self.homeward = float(os.environ.get('HOMEWARD', 1))  # Share of the windows on the last way home after a push that stay (Dec 30: a success ends the try, and the hand goes home too early). 1: as before.
        self.homes = homes.read() if self.homeward < 1 else {}
        self.pushes = float(os.environ.get('PUSH_SHARE', 0))  # Share of the windows that are pushes, at least (.33 from the block after the RL test on); the other commands give up windows for them alike. 0: as drawn, about .24.
        self.usual = 7.5 / 32  # Pushes in the draw as it is.

    def on_the_way_home(self, key, rid):
        first = self.homes.get(self.recordings[rid]['trajectory'])
        return first is not None and int(key.rsplit(':', 1)[1]) >= first

    def tilted(self, rid):
        return self.recordings[rid]['command'] == 'grasp' and (self.tilts.get(self.recordings[rid]['trajectory']) or 0) >= 10

    def __call__(self, count):
        """None of the newest corrections comes more often than about once in 42 batches (coordinator, Dec 29): a moment with two or three recordings would show them twelve times. Others are drawn in their place."""
        found, most, wanted, coins, gives = [], 2 + self.batches / 42, Counter(), {}, {}  # wanted: windows of each command still missing, as the first draw had them.
        self.batches += 1
        for turn in range(8):
            for key in self.draw(count):
                rid = self.snapshot.segments[self.snapshot.data[key][2]][0]['recording_id']
                name, command = self.corrections[rid].get('newest'), self.recordings[rid]['command']
                name = name if name in NEWEST else 'older'
                if len(found) == count:
                    continue
                if turn == 0 and self.pushes > self.usual and command != 'push' and gives.setdefault(self.corrections[rid]['attempt'], self.rng.random()) < (self.pushes - self.usual) / (1 - self.usual):
                    wanted['push'] += 1
                    continue
                wanted[command] += turn == 0
                if turn < 7 and wanted[command] < 1:
                    continue
                if turn < 7 and self.often[rid] >= (most if name != 'older' else 4 + self.batches / 25):  # A few older ones came 15 times in 100 steps.
                    continue
                if turn < 7:
                    coin = coins.setdefault(self.corrections[rid]['attempt'], self.rng.random())  # Answers to one state stay or go together.
                    if command == 'grasp' and coin >= self.upright and not self.tilted(rid):
                        continue
                if turn < 7 and self.homeward < 1 and self.on_the_way_home(key, rid) and self.rng.random() >= self.homeward:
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
