"""Counts and leak check of a combined set of corrections. Reads only. usage: counts.py NAME"""
import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, '/Users/matt/lego-robot-sft-next/src')
from so101.corrections import open_main
from so101.sft_view import SftView, current, held_sets, next_validation_piles
D = Path(os.environ['LEGO_ROOT']) / 'data'; S = D / 'corrections' / sys.argv[1] / 'sft'; r = SftView(S / 'revisions' / current(S)).report; main = open_main(D).report
rows, c = r['recordings'], r['corrections']
print('revision', current(S), 'made for', r['made_for']); print('used', len(rows), 'windows left out for a jump', sum(r['jumping_windows'].values()), 'in', len(r['jumping_windows']), '| piles', len({v['pile_sha256'] for v in rows.values()}), '| attempts or states', len({v['attempt'] for v in c.values()}))
table = defaultdict(Counter); kinds = defaultdict(Counter); states = defaultdict(set); piles = defaultdict(set)
for k, v in rows.items():
    table[v['command']][c[k]['moment']] += 1; kinds[v['command']][c[k]['kind']] += 1; piles[v['command']].add(v['pile_sha256'])
    if c[k]['same_state']: states[c[k]['same_state']].add((v['command'], k))
for k in table: print(f'{k:6}', sum(table[k].values()), 'piles', len(piles[k]), dict(table[k]), '| kinds', dict(kinds[k].most_common(8)))
print('states with 2, 3, 4, more targets', [sum(len(v) == n for v in states.values()) for n in (2, 3, 4)], sum(len(v) > 4 for v in states.values()), '| of them with several commands', sum(len({a for a, _ in v}) > 1 for v in states.values()), '| weights', Counter(str((v['weights'] or {}).get('name') if isinstance(v['weights'], dict) else v['weights'])[:40] for v in c.values()).most_common(5))
held = {main['segments'][k]['trajectory'] for k in main['validation_segments']}
groups = dict(validation={v['pile_sha256'] for v in main['recordings'].values() if v['trajectory'] in held} | set(main.get('validation_piles', {}).values()), reserved={x['pile_sha256'] for x in main['reserved_entries']}, next_validation=set(next_validation_piles(D / 'sft').values()), held_for_later={s for p in held_sets(D / 'sft').values() for s in p.values()})
mine = {v['pile_sha256'] for v in rows.values()}; print('piles shared with', {k: (len(mine & v), 'of', len(v)) for k, v in groups.items()})
E = D / 'corrections' / 'round-1-evaluation' / 'sft'; other = SftView(E / 'revisions' / current(E)).report; print('piles shared with the evaluation states', len(mine & {v['pile_sha256'] for v in other['recordings'].values()}))
dense = Counter(); seen = {}
for v in rows.values():
    p = v['trajectory'].split('/')[0]
    if p not in seen: seen[p] = len(json.loads((S.parent / 'trajectories' / v['trajectory'] / 'trajectory.json').read_text()).get('pieces', []) or [])
print('train segments', len(r['train_segments']), 'validation segments', len(r['validation_segments']))
