"""Made-up lists, only to run the code before the real ones exist: every other grasp is 'blind' throughout. usage: fake_blind.py OUT-FOLDER"""
import json, os, sys
from pathlib import Path
R, O = Path(os.environ['LEGO_ROOT']) / 'data', Path(sys.argv[1]); O.mkdir(exist_ok=True)
for name in ('sft-audited-20261226', 'corrections/all-corrections-1/sft'):
    d = R / name; c = json.loads((d / 'revisions' / json.loads((d / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
    held = {c['segments'][k]['trajectory'] for k in c['validation_segments']}
    g = [(rid, r['trajectory'] in held) for rid, r in sorted(c['recordings'].items()) if r['command'] == 'grasp']
    (O / ('MADE-UP-' + ('corrections' if 'corr' in name else 'ordinary') + '.json')).write_text(json.dumps({rid: dict(blind=i % 2 == 0, seen=1000000, closes=1000000) for i, (rid, h) in enumerate(g) if not h}))
    if any(h for _, h in g): (O / 'MADE-UP-heldout.json').write_text(json.dumps({rid: dict(blind=True, seen=60, closes=100) for rid, h in g if h}))
