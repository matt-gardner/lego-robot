"""Halves WITHIN a start, and whether the measure can see a signal at all (262ce8a1, Jan 2 05:1xZ). From the gradients halves.py keeps, try by try; no further pass through the model.
WITHIN   the eight tries of a mixed start, four against four, all 35 ways; worth counted anew in each half (success against the half's share, by its spread); ways in which a half is not mixed are left out and counted.
         Same start agrees, other starts don't: what is learned belongs to the task. Not even the same start: blame and praise of single tries is mostly chance.
ACROSS   for comparison a half of one start against a half of another, same sizes.
KNOWN    the same gradients with an outcome whose cause we know: as many 'winners' in each start as in truth, namely the tries whose drawn noise happened to push one joint furthest to the positive side,
         'eight' counted over the eight decisions the gradient has; 'all' over every decision of the try, as in truth, where the outcome hangs on all and the gradient has eight. Six joints, one after the other. Here halves of the starts must agree if the measure is any good.
Chance: outcomes shuffled within each start, 300 times; range 2.5-97.5%. Optimizer's units. FIXED before any of it was seen.
usage: within.py NAME PLAYED.pt ..."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

from halves import EACH, OUT, table

WAYS = [c for c in combinations(range(8), 4) if 0 in c]


def worth(won):
    """Of one half or start; None if it is not mixed."""
    won = np.asarray(won, float)
    return (won - won.mean()) / won.std() if 0 < won.mean() < 1 else None


def halves_of(won):
    out = []
    for a in WAYS:
        b = [i for i in range(8) if i not in a]
        u, v = worth(won[list(a)]), worth(won[b])
        if u is not None and v is not None:
            x, y = np.zeros(8), np.zeros(8)
            x[list(a)], y[b] = u, v
            out.append((x, y))
    return out


def same(won, products):
    """Mean cosine of the two halves over the ways that are mixed on both sides."""
    found = [x @ products @ y / np.sqrt((x @ products @ x) * (y @ products @ y)) for x, y in halves_of(won)]
    return (float(np.mean(found)) if found else np.nan), len(found)


def within(starts, won, products, rng, shuffles=300):
    """``starts``: {name: its eight rows}."""
    own = {s: same(won[i], products[np.ix_(i, i)]) for s, i in starts.items()}
    own = {s: v for s, v in own.items() if v[1]}
    lot = np.array([[same(won[rng.permutation(starts[s])], products[np.ix_(starts[s], starts[s])])[0] for s in own] for _ in range(shuffles)])
    names, across = list(own), []
    for _ in range(4000):
        s, t = rng.choice(len(names), 2, replace=False)
        x = halves_of(won[starts[names[s]]])
        y = halves_of(won[starts[names[t]]])
        (x, _), (y, _) = x[rng.integers(len(x))], y[rng.integers(len(y))]
        i, j = starts[names[s]], starts[names[t]]
        across.append(x @ products[np.ix_(i, j)] @ y / np.sqrt((x @ products[np.ix_(i, i)] @ x) * (y @ products[np.ix_(j, j)] @ y)))
    return own, lot, float(np.mean(across))


def pushes(files, rows):
    """Per row, joint by joint, how far its noise pushed: over the decisions the gradient has, and over all of the try."""
    eight, every, at = np.zeros((len(rows), 6)), np.zeros((len(rows), 6)), {(r['update'], r['start'], r['try']): n for n, r in enumerate(rows)}
    for file in files:
        z = torch.load(file, map_location='cpu', weights_only=False, mmap=True)
        for g, group in enumerate(z['groups']):
            for e, episode in enumerate(group):
                n = at[z['update'], g, e]
                used = set(np.random.default_rng([z['update'], g, e]).choice(len(episode.decisions), min(EACH, len(episode.decisions)), replace=False).tolist())
                for i, d in enumerate(episode.decisions):
                    drawn = torch.randn(tuple(d['latents'].shape), generator=torch.Generator().manual_seed(int(d['seed'])))
                    if i == 0 and e == 0:
                        assert torch.allclose(drawn[0], d['latents'][0], atol=1e-5), 'the noise is not the one it was played with'
                    push = drawn[1:, :d['rows'], :6].sum((0, 1)).numpy()
                    every[n] += push
                    if i in used:
                        eight[n] += push
    return dict(eight=eight, all=every)


def main(name, *files):
    z, rng = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=False), np.random.default_rng(0)
    rows, count = z['rows'], {}
    for r in rows:  # halves.py wrote a start's tries in their order.
        r['try'] = count[r['update'], r['start']] = count.get((r['update'], r['start']), -1) + 1
    own = z['gradients'].double() * z['weight'].double().sqrt() / (z['scale'].double() + 1e-12)
    products = (own @ own.T).numpy()
    of = {}
    for n, r in enumerate(rows):
        if r['outcome'] == 'mixed' and r['success'] is not None:
            of.setdefault((r['update'], r['start']), []).append(n)
    starts = {s: np.array(i) for s, i in of.items() if len(i) == 8}
    won = np.array([float(bool(r['success'])) for r in rows])
    found, lot, across = within(starts, won, products, rng)
    print(f"\n{name}: {len(starts)} mixed starts; {len(starts) - len(found)} of them can't be halved with a mix on both sides (one success or one failure)")
    for k, (s, (cosine, ways)) in enumerate(found.items()):
        low, high = np.percentile(lot[:, k], (2.5, 97.5))
        print(f"  {s} {rows[starts[s][0]]['kind']:16} {int(won[starts[s]].sum())} of 8, {ways:2} ways: {cosine:+.4f}  chance {low:+.4f} to {high:+.4f}{'  outside' if not low <= cosine <= high else ''}")
    mean, chance = np.mean([v[0] for v in found.values()]), lot.mean(1)
    print(f'WITHIN a start, mean of {len(found)}: {mean:+.4f}, chance {chance.mean():+.4f} ({np.percentile(chance, 2.5):+.4f} to {np.percentile(chance, 97.5):+.4f}), share of chance as high {(chance >= mean).mean():.2f} | ACROSS starts {across:+.4f}')
    for which, push in pushes(files, rows).items():
        for joint in range(6):
            made, mixed = won.copy(), [dict(rows[n], worth=0.) for i in starts.values() for n in i]
            for i in starts.values():
                made[i] = 0.
                made[i[np.argsort(-push[i, joint])[:int(won[i].sum())]]] = 1.
            index = np.concatenate(list(starts.values()))
            value = np.concatenate([worth(made[i]) for i in starts.values()])
            for row, v in zip(mixed, value):
                row['worth'] = v
            t = table(mixed, products[np.ix_(index, index)], np.random.default_rng(joint), 200, 200)
            f, l, _ = within(starts, made, products, np.random.default_rng(joint), 100)
            print(f"KNOWN, {which:5} decisions, joint {joint}: halves of the {len(starts)} starts {t['cosine']:+.4f} (chance {t['chance'][1]:+.4f} to {t['chance'][2]:+.4f}) | within a start {np.mean([v[0] for v in f.values()]):+.4f} (chance {np.percentile(l.mean(1), 2.5):+.4f} to {np.percentile(l.mean(1), 97.5):+.4f})")
    print('WITHIN DONE', name, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
