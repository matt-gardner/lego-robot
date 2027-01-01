"""For 21f1f7ff: the 100 whole starts of the 148 for winner, R2, R3; the 106 of the winner twice; and which corrections went into R1-R3."""
import json, os, shutil
from pathlib import Path

W, O = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'other-commands'
R = O / 'r1-compare'
first = {r['name'] for r in json.loads((O / 'EVALUATION-ONLY-test-29-piles/TEST.json').read_text()) if r['command'] == 'grasp' and r['test_kind'] == 'whole'}
for name, source, keep in (('whole-winner', 'test29-clean', first), ('whole-r2', 'test29-dagger2', first), ('whole-r3', 'test29-dagger3', first), ('106-winner-a', 'clean-exact', None), ('106-winner-b', 'clean-control', None)):
    out, source = R / name, W / 'validation' / source
    if (out / 'CLOSED').exists():
        continue
    rows = [r for r in map(json.loads, (source / 'attempts.jsonl').read_text().splitlines()) if keep is None or r['start'] in keep]
    for part in ('decisions', 'motion'):
        (out / part).mkdir(parents=True, exist_ok=True)
        for r in rows:
            for path in (source / part).glob(r['attempt'] + '.*'):
                shutil.copyfile(path, out / part / path.name)
    (out / 'attempts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / 'CLOSED').write_text(f'{len(rows)} attempts\n')
    print(name, len(rows), sum(r['success'] for r in rows), len(list((out / 'decisions').iterdir())), len(list((out / 'motion').iterdir())))
import pickle
states = pickle.loads((W / 'carry-over.pkl').read_bytes())
IN_R2 = 'dagger-1/before-lift', 'dagger-1/places-after-pick', 'dagger-1/before-lift-rest', 'dagger-2/before-lift', 'dagger-2/places-after-pick', 'dagger-2/pushes-views'
rows = [dict(recording=s['id'], part=s['part'], command=s['command'], made=s['made'], attempt=s['attempt'], decision=s['decision'], in_R1=None, in_R2=s['part'] in IN_R2, in_R3=True, draws_R3='2 or 3' if s['command'] == 'place' else 4) for s in states if s['used']]
one = {l.split()[0] for l in (O.parent / 'results/dagger-1/use.txt').read_text().splitlines() if l.strip()}
places = set(json.loads(json.dumps([s['id'] for s in states if s['part'] == 'dagger-1/places-after-pick'])))
for r in rows:
    r['in_R1'] = r['recording'] in one or r['recording'] in places
(R / 'corrections-r1-r3.json').write_text(json.dumps(rows, indent=1))
print(len(rows), sum(r['in_R1'] for r in rows), sum(r['in_R2'] for r in rows))
