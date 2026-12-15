"""Per-seed comparison of live 20-seed runs. usage: compare_live.py NAME=DIR ..."""
import json, sys
from pathlib import Path
def cls(r):
    if r.get('error'): return 'NaN'
    c = r.get('checks') or {}
    if r.get('passed'): return 'PASS'
    if c.get('deepest_overlap_le_1mm') is False: return '>1mm'
    if c.get('settled') is False: return 'unset'
    return 'other'
runs = {}
for a in sys.argv[1:]:
    n, d = a.split('=', 1)
    runs[n] = {int(p.parent.name[4:]): json.loads(p.read_text().splitlines()[-1]) for p in sorted(Path(d).glob('seed*/attempts.jsonl'))}
for n, r in runs.items():
    print(f'{n:10s} pass {sum(v.get("passed") is True for v in r.values())} of {len(r)}')
for s in range(1, 21):
    print(f'{s:2d}', ' '.join(f'{n}:{cls(r[s]) if s in r else "-":5s}' for n, r in runs.items()))
