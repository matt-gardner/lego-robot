"""The sanity reader of probe_where.py alone, on the processor: how well can this reader do with the piece's true lie, for so many states? Needs no features. usage: probe_true.py [EPOCHS] PKL..."""
from functools import lru_cache
import json
from pathlib import Path
import pickle
import sys
import hashlib

import numpy as np
import torch

import byheart as b
import probe_where as w


@lru_cache(maxsize=None)
def plan_of(pile):
    return json.loads((b.ROOT / 'data/piles' / pile / 'pile.json').read_text())['plan']


def main():
    epochs, files = (int(sys.argv[1]), [f for f in sys.argv[2:] if f != 'split'])
    torch.set_num_threads(4)
    ways, true, side, piles, parts = [], [], [], [], []
    for file in files:
        folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
        for r in pickle.loads(Path(file).read_bytes()):
            own = np.full((w.MOST, 6), np.nan, np.float32)
            found = w.wanted(r, folder)
            own[:len(found)] = found
            ways.append(own), true.append(w.truth(r, folder)), piles.append(r['id'].split('/')[0])
            doc = json.loads((folder / r['id'] / 'trajectory.json').read_text())
            parts.append(plan_of(piles[-1])[doc['command']['target_index']]['part_id'])
            side.append(np.r_[np.ravel(r['sample']['history_state'][-1]), np.ravel(r['sample']['entity_box'])].astype(np.float32))
    ways, side, piles, true = torch.tensor(np.array(ways)), torch.tensor(np.array(side)), np.array(piles), torch.tensor(np.array(true)).half()
    side = (side - side.mean(0)) / (side.std(0) + 1e-3)
    fold, need = np.array([int(hashlib.sha256(f'probe {p}'.encode()).hexdigest(), 16) % 5 for p in piles]), np.linalg.norm(ways[:, 0, 3:].numpy(), axis=1)
    from collections import Counter, defaultdict
    many = Counter(Counter(piles).values())
    print(len(piles), 'states', len(set(piles)), 'piles; piles by how many states', dict(sorted(many.items())), '| different parts', len(set(parts)), flush=True)
    if 'split' in sys.argv:  # At the same number of states: one a pile, or as many as there are of few piles (coordinator)?
        for count in (450, 200):
            for how in ('one a pile', 'few piles, all of theirs', 'one a pile, half as many'):
                for repeat in range(3):
                    said = []

                    def choose(train, how=how, repeat=repeat):
                        rng, of = np.random.default_rng([repeat, len(train)]), defaultdict(list)
                        for i in rng.permutation(train):
                            of[piles[i]].append(i)
                        order = [p for p in rng.permutation(sorted(of))]
                        if how.startswith('few'):
                            order.sort(key=lambda p: -len(of[p]) + rng.random())  # The fullest first.
                            found = [i for p in order for i in of[p]][:count]
                        else:
                            found = [of[p][0] for p in order][:count // (2 if 'half' in how else 1)]
                        said.append((len(found), len({piles[i] for i in found}), len({parts[i] for i in found})))
                        return np.sort(np.array(found))
                    w.one_place(true, side, ways, piles, fold, need, f'{how}, {count}', 1., max(epochs, 1200 * 64 // count), 'cpu', choose)
                    print('      states, piles, parts taught', said[0], flush=True)
        return
    for key, seen in (('nothing', torch.zeros(len(piles), 1, 1, dtype=torch.float16)), ('true', true)):
        for share in (1., .33):
            w.one_place(seen, side, ways, piles, fold, need, key, share, epochs, 'cpu')


if __name__ == '__main__':
    main()
