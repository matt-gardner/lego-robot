"""The draw of loop_fresh.py without trainer and pictures: 100 steps from the state fresh.json now holds. What does a step consist of? CPU, seconds. usage: FRESH_RETRY=2,2 draw_try.py"""
from collections import Counter
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace as S

import numpy as np

import loop_fresh as F


def main():
    state = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/loop-1/fresh.json').read_text())
    f = F.Fresh.__new__(F.Fresh)
    f.about, f.drawn, f.last, f.line_drawn = state['about'], Counter(state['drawn']), dict(state['last']), Counter(state['line_drawn'])
    f.keys, f.lock, f.rng = {rid: ('x', [f'{rid}:{i}' for i in range(20)]) for rid in f.about}, threading.Lock(), np.random.default_rng(0)
    n = lambda key, usual: int(os.environ.get(key, usual))
    f.most, f.quick, f.gap, f.every, f.lines, f.far, f.ends = n('FRESH_MOST', 24), 2, 8, 100, n('FRESH_LINES', 12), n('FRESH_FAR', 0), n('FRESH_ENDS', 0)
    f.retries, f.held = [int(x) for x in os.environ.get('FRESH_RETRY', '0,0').split(',')], set(json.loads((F.W / 'held-sets.json').read_text())['piles'])
    f.sft = S(mix=S(tally=Counter()))
    f.withdraw()
    f.step = start = max(f.last.values())
    sizes, before, kinds = [], Counter(f.drawn), f.retry_kinds()
    for _ in range(100):
        f.step += 1
        some = f.choose()
        sizes.append(len(some))
        names = [key.rsplit(':', 1)[0] for _, key in some]
        assert len(set(names)) == len(names), 'one lesson twice in a step'
        assert not {f.about[rid]['trajectory'].split('/')[0] for rid in names} & f.held, 'a held-back pile'
        assert not set(names) & f.gone, 'a withdrawn lesson'
    again = Counter({rid: f.drawn[rid] - before[rid] for rid in f.drawn if f.drawn[rid] > before[rid]})
    own = [n for rid, n in again.items() if (kinds.get(f.about[rid]['trajectory']) or [None])[0]]
    print('from step', start, '| windows a step', min(sizes), 'to', max(sizes), '|', {k: round(v / 100, 2) for k, v in sorted(f.sft.mix.tally.items())})
    print('lessons after an empty closing used', len(own), 'most often', max(own, default=0), 'times in 100 steps; any lesson most often', max(again.values()))


if __name__ == '__main__':
    main()
