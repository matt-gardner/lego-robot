"""Control: is the shifted box really used by the shared sampling? And: first decisions of whole grasps, and picture and box exchanged together. usage: follow_more.py check | run 0|1"""
import json, sys, time, numpy as np, follow_box as f
by = {x['attempt']: x for x in f.lines()}; picked = json.loads((f.OUT/'picked.json').read_text()); rng = np.random.default_rng(11); M = f.H/'follow_more'; M.mkdir(exist_ok=True)
whole = [x for x in f.lines() if x['kind'] == 'whole']; early = []
for j, i in enumerate(rng.permutation(len(whole))[:24]):
    r = f.facts(whole[i]); n = (0, 1, 2)[j % 3]
    if len(r) > n: early.append(dict(r[n], group='early'))
rows = early + [r for r in picked if r['group'] == 'late'][:12] + [r for r in picked if r['group'] == 'hover'][:12]
def both(r, base):
    """Picture and box of another attempt of the group, whose piece lies elsewhere; arm and history stay. Returns also where that piece is."""
    pool = [q for q in rows if q['group'] == r['group'] and q['attempt'] != r['attempt'] and (r['group'] != 'early' or q['n'] == r['n'])]; q = pool[int(rng.integers(len(pool)))]; d = f.attempt(by[q['attempt']])[3]
    return dict(base, images=d['images'][q['n']], entity_box=d['entity_box'][q['n']], entity_visibility=d['entity_visibility'][q['n']]), dict(base, entity_box=d['entity_box'][q['n']], entity_visibility=d['entity_visibility'][q['n']]), q
if sys.argv[1] == 'check':
    policy = f.model(); r = early[0]; v = f.variants(by[r['attempt']], r, f.others_for(rows, by)); two = [v['base'], v['out'], v['left'], v['picture']]; mine = f.plans(policy, two, [3, 4]); usual = policy.decide([two[i] for i in (0, 0, 1, 1, 2, 2, 3, 3)], [3, 4] * 4)[0].reshape(4, 2, 50, 6)
    print('shared against usual sampling, largest difference', np.abs(mine - usual).max(), '| largest change by the shifts', [float(np.abs(usual[i] - usual[0]).max().round(3)) for i in (1, 2, 3)]); print([(x['n'], round(x['gap_mm']), round(x['time_s'], 1)) for x in early])
else:
    policy = f.model(); others = f.others_for(rows, by); told = []
    for i, r in enumerate(rows):
        q = None; base = f.sample(f.attempt(by[r['attempt']])[3], r['n']); b, box, q = both(r, base); told.append((r['attempt'], r['n'], q['attempt'], q['n']))
        if i % 2 != int(sys.argv[2]): continue
        v = f.variants(by[r['attempt']], r, others) if r['group'] == 'early' else dict(base=base); v.update(both=b, otherbox=box); np.savez(M/f"{r['group']}-{r['attempt']}-{r['n']}.npz", **dict(zip(v, f.plans(policy, list(v.values()), [500 * i + e for e in range(8)])))); f.say(i + 1, len(rows), f.split)
    (M/'rows.json').write_text(json.dumps([dict(r, other=t[2], other_n=t[3]) for r, t in zip(rows, told)]))
