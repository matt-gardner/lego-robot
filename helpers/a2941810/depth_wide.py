"""Control for depth_first.py: the depth answer at random moments of all distances. CPU. usage: depth_wide.py WEIGHTS"""
import json
from pathlib import Path
import sys

import numpy as np

rows = [json.loads(line) for line in (Path(__file__).parent / f"depth-first-{sys.argv[1].replace('/', '-')}-wide.jsonl").read_text().splitlines()]
said, true = np.array([np.mean(r['said'][:3]) for r in rows]), np.array([r['true_now'] for r in rows])
rank = lambda a: np.argsort(np.argsort(a))
for low, high in ((0, 1000), (0, 100), (100, 150), (150, 1000)):
    k = (true >= low) & (true < high)
    if k.sum() > 8:
        print(f'{low}-{high} mm: {k.sum()} | true {np.percentile(true[k], [10, 50, 90]).round()} said {np.percentile(said[k], [10, 50, 90]).round()} | rank correlation {np.corrcoef(rank(said[k]), rank(true[k]))[0, 1]:.2f} | typical error {np.median(abs(said - true)[k]):.0f} mm = {np.median(abs(said / true - 1)[k]):.0%}, of always saying the median {np.median(abs(np.median(true[k]) - true[k])):.0f} mm')
