"""Keeps the rows of depth_first.py whose first entity at that very decision was the piece (the order is shuffled at each decision). usage: depth_keep.py"""
import json
from pathlib import Path

import depth_first as f

W = Path(__file__).parent
if __name__ == '__main__':
    for suffix, some in (('', f.cases), ('-wide', f.wide)):
        first = {(row['attempt'], row['back']): (sample['roles'][0], row['true_now']) for row, sample, _, _ in some()}
        rows = [json.loads(line) for line in (W / f'depth-first-loop-1-live-step-280-mean{suffix}.jsonl').read_text().splitlines()]
        own = [r for r in rows if first[r['attempt'], r['back']][0] == 'object']
        assert all(abs(first[r['attempt'], r['back']][1] - r['true_now']) < 1e-6 for r in rows), 'not the same decisions'
        (W / f'depth-first-piece-first{suffix}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in own))
        print(suffix or 'closing', len(own), 'of', len(rows))
