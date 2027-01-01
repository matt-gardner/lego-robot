"""The place starts of 21f1f7ff (results/places-drift) in the form validate.py plays (STARTS=...). usage: drift_starts.py"""
import json
from pathlib import Path
B, W = Path('/Users/matt/data/dockyard/lego-planner-takeover/results/places-drift'), Path(__file__).parent
for part in ('training', 'validation'):
    rows = [dict(name=f'{"dt" if part == "training" else "dv"}{i:03}', number=s['seed'] % 1000, seed=s['seed'] // 1000,  # validate.py makes the noise from 1000 * seed + number.
                 kind='late', command='place', trajectory=s['trajectory'], late=s['late'], target=s['target'], use='evaluation only' if part == 'validation' else 'training pile', source=s) for i, s in enumerate(json.loads((B / f'starts-{part}.json').read_text()))]
    (W / f'drift-{part}.json').write_text(json.dumps(rows, indent=1)); print(part, len(rows), 'starts on', len({r['trajectory'].split('/')[0] for r in rows}), 'piles')
