"""Which grouping of 128 episodes learns most? Simulation with difficulties fitted to the run's own outcomes.
An episode's score vector is c*(y-p)*(common + own direction) + noise; the true gradient of a start is c*p(1-p)*direction.
Printed: mixed blocks, episodes with an advantage, signal-to-noise (squared, relative to 16x8 as now), and cosine of the expected gradient with the unweighted one."""
import json, sys, torch, numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import comb, expit
import os; c = torch.load(os.environ['LEGO_ROOT'] + '/outputs/grasp-rl-1/training/state.pt', map_location='cpu', mmap=True, weights_only=False)['curriculum']
rows = [(g['successes'], g['episodes']) for g in c['groups'] if g['place'] == 'front']; k, n = map(np.array, zip(*rows))
x, w = hermegauss(60); w = w / w.sum()
fit = max(((np.log((comb(n, k)[:, None] * expit(m + s * x) ** k[:, None] * expit(-m - s * x) ** (n - k)[:, None]) @ w).sum(), m, s) for m in np.arange(-3, 2, .1) for s in np.arange(.1, 5, .1)))
_, M, S = fit; print(f'front groups {len(k)}: success {k.sum()}/{n.sum()}, mixed {np.mean((k > 0) & (k < n)):.2f}; fit: logit mean {M:.1f}, spread between starts {S:.1f}')
g = np.random.default_rng(0); T = 40000

def block(y, how, extra=None):
    """Advantages of blocks (last axis). ``std``: as now. ``loo``: against the mean of the others, exactly unbiased; ``extra``: outcomes of an earlier block of the same start added to the baseline."""
    m = y.shape[-1]
    if how == 'std':
        d = y.std(-1, keepdims=True); return np.where(d > 0, (y - y.mean(-1, keepdims=True)) / np.where(d > 0, d, 1), 0)
    others, count = y.sum(-1, keepdims=True) - y, m - 1
    if extra is not None: others, count = others + extra.sum(-1, keepdims=True), count + extra.shape[-1]
    return y - others / count

def report(name, parts, base=[None]):
    """parts: (p, y, a) with one row of blocks per update, blocks x episodes."""
    signal = sum((a * (y - p[..., None])).sum((1, 2)) for p, y, a in parts)  # Along the common direction, in units of c.
    power = sum((a ** 2).sum((1, 2)) for p, y, a in parts)  # Noise power per dimension.
    own = sum((a * (y - p[..., None])).sum(2) for p, y, a in parts) if len({p.shape for p, _, _ in parts}) == 1 else None  # Per recording; both blocks of one belong together.
    snr = signal.mean() ** 2 / (power.mean() * NOISE + signal.var() + OWN * (own ** 2).sum(1).mean())
    if base[0] is None: base[0] = snr
    mixed = np.mean([((y.sum(-1) > 0) & (y.sum(-1) < y.shape[-1])).mean() for p, y, a in parts for _ in range(y.shape[1])])
    used = sum((a != 0).sum((1, 2)).mean() for p, y, a in parts)
    P = np.concatenate([p.ravel() for p, _, _ in parts]); W = np.concatenate([(a * (y - p[..., None])).sum(-1).ravel() for p, y, a in parts]); Q = P * (1 - P)
    share = lambda lo, hi: W[(P > lo) & (P <= hi)].sum() / W.sum()
    print(f'{name:46s} mixed {mixed:.0%}  episodes used {used:5.1f}/128  value {snr / base[0]:.2f}  gradient from p<10% {share(0, .1):.0%}, 10-90% {share(.1, .9):.0%}, >90% {share(.9, 1):.0%}')

def draw(groups, pick=None):
    if pick is None: return M + S * g.standard_normal((T, groups))
    # A predictor that explains a share R2 of the differences between starts; the best-looking are taken out of many.
    R2, many = pick; known = np.sqrt(R2) * S * g.standard_normal((T, many)); best = np.take_along_axis(known, np.abs(M + known).argsort(-1)[:, :groups], -1)
    return M + best + np.sqrt(1 - R2) * S * g.standard_normal((T, groups))

def play(l, m): p = expit(l); return p, (g.random((*l.shape, m)) < p[..., None]).astype(float)

for NOISE, OWN in ((n, o) for n in (5., 50.) for o in (0., 5., 50.)):
    print('\nnoise power per episode', NOISE, '| power of what each problem pulls its own way', OWN); report.__defaults__[0][0] = None
    for how in ('std', 'loo'):
        for groups, m in ((16, 8), (32, 4), (64, 2)):
            p, y = play(draw(groups), m); report(f'{groups}x{m} {how}', [(p, y, block(y, how))])
    for slope in (.5, 1., 2.):
        for shift in (.75, 1.5):
            for how in ('std', 'loo'):
                l = draw(16); p, y = play(l, 4); s = y.sum(-1); move = np.where(s == 0, 1, np.where(s == 4, -1, 0)) * slope * shift
                p2, y2 = play(l + move, 4); a2 = block(y2, how)
                if how == 'loo': a2 = np.where((move == 0)[..., None], block(y2, how, y), a2)
                report(f'4+4 {how}, {slope:g} logit/s, moved {shift:g} s', [(p, y, block(y, how)), (p2, y2, a2)])
    for R2 in (.1, .3, .6):
        for groups, m in ((16, 8), (32, 4)):
            p, y = play(draw(groups, (R2, 4 * groups)), m); report(f'predicted (R2 {R2:g}, best of 4), {groups}x{m} std', [(p, y, block(y, 'std'))])
