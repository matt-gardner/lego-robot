"""halves.py against made-up gradients whose signal is known. usage: test_halves.py"""
import numpy as np

from halves import table

rng = np.random.default_rng(0)
size, tries = 4000, 8


def made(starts, signal):
    """Winners' gradients carry the common direction; all carry noise and something of their start."""
    common, rows, g = rng.normal(size=size) / size ** .5, [], []
    for s in range(starts):
        own, won = rng.normal(size=size) / size ** .5, np.array([1] * 4 + [0] * 4)
        for w in won:
            rows.append(dict(update=0, start=s, worth=2. * w - 1))
            g.append(w * signal * common + 3 * own + rng.normal(size=size) / size ** .5)
    g = np.array(g)
    return rows, g @ g.T


rows, products = made(20, 0.)
t = table(rows, products, rng)
print('no signal', t)
assert abs(t['cosine']) < .03 and t['chance'][1] < t['cosine'] < t['chance'][2]
rows, products = made(20, .2)
t = table(rows, products, rng)
# A start: 4 * .2 of the common direction, noise 8 ** .5: r = .64 / 8 = .08; halves of ten: .8 / 1.8 = .44.
print('signal', t)
assert abs(t['cosine'] - .444) < .06 and abs(t['a_start'] - .074) < .02 and abs(t['chance'][0]) < .03 and t['beyond'] == 0
need = .3 / .7 * 10 * (1 - t['cosine']) / t['cosine']
assert 4 < need < 7, need
print('fine; starts for .3:', round(need, 1))
