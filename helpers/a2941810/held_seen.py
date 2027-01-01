"""What of the measured pieces and piles has ever been drawn (262ce8a1, Jan 1)? Counts for the 58 held-back sets: the same sets, the same pieces, other lessons on the same piles; loop answers by fresh.json (up to its last save), older corrections and ordinary recordings by what their sets hold. CPU. usage: held_seen.py"""
from collections import Counter
import json
import os
from pathlib import Path

W, P, R = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT'])
mine = [r for own in json.loads((W / 'held-sets.json').read_text())['lines'].values() for r in own]
his = [json.loads(line) for line in (P / 'work/sight-sets/EVALUATION-ONLY-distance-sets.jsonl').read_text().splitlines()]
fresh = json.loads((R / 'outputs/loop-1/fresh.json').read_text())
lines = {r['trajectory']: r for f in ('answered', 'answered-held') for r in map(json.loads, (P / f'loop/{f}.jsonl').read_text().splitlines())}
correct = json.loads(next((R / f"data/corrections/{os.environ['CORRECTIONS']}/sft").glob('CURRENT*'), Path('/dev/null')).read_text() or '{}') if False else None
for title, own, piece in (('my 30', mine, lambda r: r['target']), ('the 28 of 21f1f7ff', his, lambda r: r['piece'])):
    piles, pieces, sets = {r['trajectory'].split('/')[0] for r in own}, {(r['trajectory'].split('/')[0], piece(r)) for r in own}, {r['trajectory'] for r in own}
    print(f'\n{title}: {len(piles)} piles, {len(pieces)} pieces, {len(sets)} answers')
    tally = {k: Counter() for k in ('the same sets', 'other lessons, same piece', 'other lessons, other pieces')}
    for rid, about in fresh['about'].items():
        t = about['trajectory']
        if t.split('/')[0] not in piles:
            continue
        key = 'the same sets' if t in sets else 'other lessons, same piece' if (t.split('/')[0], lines.get(t, {}).get('target')) in pieces else 'other lessons, other pieces'
        n, last = fresh['drawn'].get(rid, 0), fresh['last'].get(rid, -1)
        tally[key]['answers'] += 1
        tally[key]['ever drawn'] += n > 0
        tally[key]['windows drawn'] += n
        tally[key]['answers drawn since step 390'] += last >= 390
        tally[key]['of these distance sets'] += last >= 390 and bool(about.get('line'))
    for key, t in tally.items():
        print(' loop answers,', key, dict(t))
    for name in ('corrections/' + os.environ['CORRECTIONS'], os.environ.get('ORDINARY_SET', 'sft-audited-20261226')):
        reports = sorted((R / 'data' / name).glob('**/revisions/*/*.json'), key=lambda f: f.stat().st_mtime) or sorted((R / 'data' / name).glob('**/view.json'))
        if not reports:
            print('  no report found for', name)
            continue
        rows = json.loads(reports[-1].read_text())['recordings'].values()
        here = [r for r in rows if r['trajectory'].split('/')[0] in piles]
        print(f"  {name}: {len(here)} recordings on these piles, of these on the measured piece {sum((r['trajectory'].split('/')[0], r.get('target_index', r.get('target'))) in pieces for r in here)}", '| fields', sorted(here[0])[:12] if here else '')
