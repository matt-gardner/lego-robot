"""How much of a small offset does one plan correct? Slope of the planned way on the planner's way, held-out states. CPU. usage: pull.py"""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from shift import *
import shift


def ways(part):
    out, samples, limits = [], kept['samples'] if part == 'states' else [s for s, _ in kept['cache']], kept['limits'][0]
    for i, s in enumerate(samples):
        last = s['history_action'].numpy()[-1] * np.array(norm['action_std']) + np.array(norm['action_mean'])
        want = rad(found['k'][f'{part}_wanted'][i], limits); plans = {n: rad(found[n][f'{part}_plans'][0, i], limits) for n in found}
        zero = robot.hand(want[0])  # The planner's first target is the target of now, without the weight lead.
        r = dict(pile=meta['piles'][i] if part == 'states' else windows[i]['recording'].split('-')[0], command=meta['states'][i].split('/')[0] if part == 'states' else windows[i]['command'], want=[parts(robot.hand(want[k]), zero) for k in ROWS], jaw=abs(want[49][5] - want[0][5]))
        r.update({n: [parts(robot.hand(plans[n][k]), zero) for k in ROWS] for n in found})
        out.append(r)
    return out


for part in ('states', 'windows'):
    rows = ways(part)
    for low, high in ((3, 15), (15, 40), (40, 1000)):
        own = [r for r in rows if low <= np.linalg.norm(r['want'][2]) < high]
        piles = sorted({r['pile'] for r in own})
        for commands in (('grasp', 'place'), ('grasp', 'place', 'push', 'view')):
            some = [r for r in own if r['command'] in commands]
            if len(some) < 10: continue
            line = []
            for n in found:
                for t, s in ((0, '0.5 s'), (2, '1.7 s')):
                    def share(rs):
                        a, b = np.array([r['want'][t] for r in rs]).ravel(), np.array([r[n][t] for r in rs]).ravel()
                        return (a @ b) / max(a @ a, 1e-9)
                    by = {p: [r for r in some if r['pile'] == p] for p in piles}; by = {p: v for p, v in by.items() if v}; keys = list(by)
                    drawn = [share([r for j in rng.integers(len(keys), size=len(keys)) for r in by[keys[j]]]) for _ in range(500)]
                    line.append(f"{n} {s} {share(some):.2f} [{np.percentile(drawn, 2.5):.2f} {np.percentile(drawn, 97.5):.2f}]")
            still = [r for r in rows if np.linalg.norm(r['want'][2]) < 3]
            print(part, f'way {low}-{high} mm', '+'.join(commands), len(some), 'plans; share of the way corrected:', ' | '.join(line))
    still = [r for r in rows if np.linalg.norm(r['want'][2]) < 3]
    print(part, 'planner stays (<3 mm):', len(still), {n: np.mean([r[n] for r in still], 0).round(1).tolist() for n in found}, '(out, up, side after 0.5/1.0/1.7 s)')

# The corrections and ordinary windows it learned from: how often is there a small way to be seen in the first 0.5 s?
