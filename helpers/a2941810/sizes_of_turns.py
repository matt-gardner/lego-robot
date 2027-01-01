"""How do the taught turn answers divide, by how far the hand still has to turn and what the answer does? One file at a time, CPU, under 2 GB."""
from collections import Counter
import gc
from pathlib import Path
import pickle
import sys

import numpy as np

import quick


def main():
    measure = quick.Quick()
    for file in sys.argv[1:]:
        rows = [r for r in pickle.loads(Path(file).read_bytes()) if r.get('wanted') is not None and r['need'] is not None]
        need, turn = np.array([r['need'] for r in rows]), np.degrees([r['wanted'][-1, 4] - r['applied'][4] for r in rows])
        soon = np.degrees([r['wanted'][14, 4] - r['applied'][4] for r in rows])
        first, way, drop, _ = measure([r['wanted'] for r in rows], [r['applied'] for r in rows])
        size = np.abs(turn)
        share = lambda pick: f'{pick.mean():.0%}'
        middle = (size > 5) & (size <= 20)
        print(f'{file:28} {len(rows):5} answers, {len({r["pile"] for r in rows}):4} piles | turns up to 2 deg {share(size <= 2)}, 2-5 {share((size > 2) & (size <= 5))}, 5-20 {share(middle)}, over 20 {share(size > 20)} | of 5-20: closes in rows 0-14 {share(first[middle] < 15) if middle.any() else "-"}, done by row 14 {np.median(np.abs(soon[middle]) / size[middle]) if middle.any() else 0:.2f}, piles {len({r["pile"] for r, m in zip(rows, middle) if m})} | turn on need, slope {np.dot(turn, need) / max(np.dot(need, need), 1e-6):.2f}', flush=True)
        del rows
        gc.collect()


if __name__ == '__main__':
    main()
