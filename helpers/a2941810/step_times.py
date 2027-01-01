"""Step times of a run between two moments (HH:MM:SS UTC today), without the step after a scoring. usage: step_times.py RUN FROM TO [FROM TO]"""
import calendar
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

steps = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs' / sys.argv[1] / 'training/sft_training.json').read_text())['steps']
day = time.gmtime()
at = lambda text: calendar.timegm((day.tm_year, day.tm_mon, day.tm_mday, *map(int, (text + ':00:00').split(':')[:3]), 0))
found, rng = [], np.random.default_rng(0)
for low, high in zip(sys.argv[2::2], sys.argv[3::2]):
    own = [s for before, s in zip(steps, steps[1:]) if at(low) <= s['completed_at'] - s['step_seconds'] and s['completed_at'] <= at(high)]
    gaps = np.array([s['step_seconds'] for s in own])
    keep = gaps < 3 * np.median(gaps)
    found.append(gaps[keep])
    print(f'{low}-{high}: {keep.sum()} steps {own[0]["step"]}-{own[-1]["step"]}, median {np.median(gaps[keep]):.2f} s, mean {gaps[keep].mean():.2f} s; waited for corrections {np.mean([s["corrections_wait_seconds"] for s in own]):.2f} s, for data {np.mean([s["data_seconds"] for s in own]):.2f} s a step; left out {(~keep).sum()}')
if len(found) == 2:
    change = lambda f, a, b: 100 * (f(b) / f(a) - 1)
    many = [change(np.mean, rng.choice(found[0], len(found[0])), rng.choice(found[1], len(found[1]))) for _ in range(4000)]
    print(f'change: mean {change(np.mean, *found):+.1f} % (95% range {np.percentile(many, 2.5):+.1f} to {np.percentile(many, 97.5):+.1f}), median {change(np.median, *found):+.1f} %')
