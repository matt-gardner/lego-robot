"""Splits the newest corrections of a finished set by where they come from, so that the RL run's own ones are not lost among the older rounds. A new revision of the same set. usage: name_sets.py rlN [OWN-WEIGHT REST-WEIGHT]
rl1: dagger rounds, heaps (weight 1); rl1-own: corrections of the RL run's tries and pushes between strokes; rl1-rest: taken over at rest, under way or standing ready."""
import hashlib, json, os, sys
from collections import Counter
from pathlib import Path
name, own, rest = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.5, float(sys.argv[3]) if len(sys.argv) > 3 else .3
C = Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{name}/sft'
r = json.loads((C / 'revisions' / json.loads((C / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
of = {}
for f in [*Path(f'rl-{name}').glob('other-commands_*.txt'), *Path(f'rl-{name}').glob('corrections_grasp-down-*.txt'), *Path(f'rl-{name}').glob('corrections_grasp-tilt-*.txt')]:  # Scenes on the way down (Dec 30): with the run's own ones, for the same fault.
    kind = 'rl1-tilt' if 'grasp-tilt-' in f.name else 'rl1-down' if 'grasp-down-' in f.name else 'rl1-rest' if '_rest-' in f.name or 'crowd-rest-' in f.name else 'rl1-own' if any(x in f.name for x in ('commands_rl-', 'commands_crowd-', 'commands_elsewhere-', 'commands_stand-mass-', 'commands_wrong-piece-', 'between-strokes', 'commands_hover-')) else None
    of.update({line.strip(): kind for line in f.read_text().splitlines() if line.strip() and kind})
short = {k.split('/')[-1]: v for k, v in of.items()}
listed = Path(os.environ['LEGO_PLANNER']) / 'results/short-second-strokes.txt'  # From 05e6eddd (Dec 30): pushes after a first stroke with 8 to 25 mm to go. In practice-2 half of the failed pushes ended 8 to 15 mm off, the hand going away.
strokes = {line.split('/')[-1].strip() for line in listed.read_text().splitlines() if line.strip()} if listed.exists() else set()
for rid, e in r['corrections'].items():
    if str(e.get('newest', '')).startswith('rl1'):
        t = r['recordings'][rid]['trajectory']
        e['newest'] = short.get(rid) or short.get(t.split('/')[-1]) or 'rl1'
        if t.split('/')[-1] in strokes and r['recordings'][rid]['command'] == 'push':
            e['newest'] = 'rl1-short'
few = Counter((e.get('newest'), r['recordings'][rid]['command']) for rid, e in r['corrections'].items())
for rid, e in r['corrections'].items():  # A handful of one command would come up again and again: these stay among the older rounds.
    if e.get('newest') in ('rl1-own', 'rl1-rest', 'rl1-tilt', 'rl1-short') and few[e['newest'], r['recordings'][rid]['command']] < 30:
        e['newest'] = 'rl1'
few = Counter((e.get('newest'), r['recordings'][rid]['command']) for rid, e in r['corrections'].items())
for rid, e in r['corrections'].items():
    if e.get('newest') == 'rl1' and few['rl1', r['recordings'][rid]['command']] < 30:
        del e['newest']  # Still too few: drawn like any older correction.
count = Counter((e['newest'], r['recordings'][rid]['command']) for rid, e in r['corrections'].items() if str(e.get('newest', '')).startswith('rl1'))
r['set_weights'] = {**{k: v for k, v in (r.get('set_weights') or {}).items() if not k.startswith('rl1-')}, **{k: v for k, v in (('rl1-own', own), ('rl1-rest', rest), ('rl1-down', float(os.environ.get('DOWN', 13))), ('rl1-tilt', float(os.environ.get('TILT', 5))), ('rl1-short', float(os.environ.get('SHORT', 3)))) if any(n == k for n, _ in count)}}
if 'rl1-down' in {n for n, _ in count}:  # So many scenes on the way down take their place from the older rounds, not from "close now".
    r['set_weights']['grasp-close-now-more-20261226'] = float(os.environ.get('CLOSE_NOW', 8))
body = (json.dumps(r, indent=1, sort_keys=True, allow_nan=False) + '\n').encode(); rev = hashlib.sha256(body).hexdigest()
(C / 'revisions' / rev).mkdir(exist_ok=True); (C / 'revisions' / rev / 'collection.json').write_bytes(body); (C / 'CURRENT.json').write_text(json.dumps(dict(revision=rev)))
print('NAMED', name, rev[:12], dict(count), r['set_weights'])
for old in sorted((C / 'indexes').glob('*-v1.json'), key=lambda p: p.stat().st_mtime)[-1:]:  # The index says nothing about names: the same with the new revision.
    t = json.loads(old.read_text())
    if t['revision'] != rev:
        assert t['segments'].keys() == r['segments'].keys(), 'other segments'
        t['revision'] = rev; new = C / 'indexes' / f'{rev}-v1.json'; new.write_text(json.dumps(t)); print('index carried over', new.name[:12])
