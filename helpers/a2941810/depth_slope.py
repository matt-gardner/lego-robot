"""Does the model's depth answer follow the true distance at the first closing at all, or does it say what is usual there? CPU. usage: depth_slope.py WEIGHTS"""
import json
from pathlib import Path
import sys

import numpy as np

rows = [json.loads(line) for line in (Path(__file__).parent / f"depth-first-{sys.argv[1].replace('/', '-')}.jsonl").read_text().splitlines()]
rng = np.random.default_rng(0)
for title, keep in (('last decision', lambda r: r['back'] == 0), ('the one before', lambda r: r['back'] == 1), ('both, over 90 mm away', lambda r: r['true_now'] > 90), ('both, 50-90 mm away', lambda r: 50 < r['true_now'] <= 90)):
    own = [r for r in rows if keep(r) and r['true_now'] > 30 and (r['pixels'] or 0) > 200]
    said, true, miss = (np.array(v) for v in ([np.mean(r['said'][:3]) for r in own], [r['true_now'] for r in own], [r['ray'] for r in own]))
    i = rng.integers(len(own), size=(1000, len(own)))
    slopes = [np.polyfit(true[k], said[k], 1)[0] for k in i]
    rank = lambda a: np.argsort(np.argsort(a))
    print(f'{title}: {len(own)} | true {np.percentile(true, [10, 50, 90]).round()} said {np.percentile(said, [10, 50, 90]).round()} | rank correlation {np.corrcoef(rank(said), rank(true))[0, 1]:.2f} | slope {np.polyfit(true, said, 1)[0]:.2f} (95% {np.percentile(slopes, 2.5):.2f} to {np.percentile(slopes, 97.5):.2f}) | typical error {np.median(abs(said - true)):.0f} mm, of always saying the median {np.median(abs(np.median(true) - true)):.0f} mm')
