"""outputs/grpo-2/evaluations.jsonl for the dashboard (262ce8a1, Jan 1 22:5xZ; times and pushes/views Jan 2 01:5xZ, Matt): one line a measurement of the fixed tasks, measurements of the same weights added up. Made anew from the plays each time; only closed measurements count.
{"update": N, "at": ISO time the last one ended, "counts": {KIND: {"successes", "episodes", "success_s": mean seconds of the successes, from the model's takeover to the recognised success}},
 "tries": {START: {"kind", "seeds", "won", "seconds": null where it failed}}}. Pushes and views are never part of the 156 (stop rule). Updates 0, 3 and 5 are grpo-1's (weights before it, after its cycles 3 and 5).
usage: grpo2_evaluations.py      also prints the mean time per kind and its change on tries won both before RL and now (same start, same seed)"""
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from play_groups import group_of

P, OUT = Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(os.environ['LEGO_ROOT']) / 'outputs/grpo-2/evaluations.jsonl'
REST = dict(grasp='grasp from rest', place='place from rest', far='place, far goal, from rest', piece='far piece, from rest', push='push from rest', view='view from rest')
HALF = dict(grasp='grasp, half done', place='place, half done', push='push, half done', view='view, half done')


def line(update, folders):
    counts, tries = defaultdict(lambda: dict(successes=0, episodes=0, success_s=None)), {}
    for folder in folders:
        for row in sorted(map(json.loads, (P / folder / 'attempts/attempts.jsonl').read_text().splitlines()), key=lambda r: (r['start'], r['number'])):
            if row.get('success') is None:
                continue
            kind, won = REST[group_of(row)] if row['test_kind'] == 'whole' else HALF[row['command']], bool(row['success'])
            counts[kind]['successes'] += won
            counts[kind]['episodes'] += 1
            own = tries.setdefault(row['start'], dict(kind=kind, seeds=[], won=[], seconds=[]))
            own['seeds'].append(row['seed'])
            own['won'].append(won)
            own['seconds'].append(row['outcome'].get('episode_s') if won else None)
    for kind, count in counts.items():
        seconds = [s for t in tries.values() if t['kind'] == kind for s in t['seconds'] if s is not None]
        count['success_s'] = round(float(np.mean(seconds)), 2) if seconds else None
    at = datetime.fromtimestamp(max((P / f / 'attempts/CLOSED').stat().st_mtime for f in folders), timezone.utc).isoformat(timespec='seconds')
    return dict(update=update, at=at, counts={kind: counts[kind] for kind in [*REST.values(), *HALF.values()] if kind in counts}, tries=tries)


def both(before, now):
    """{kind: [(seconds before, seconds now) of every try won both times]}"""
    found = defaultdict(list)
    for start, own in now['tries'].items():
        old = before['tries'].get(start)
        then = dict(zip(old['seeds'], old['seconds'])) if old else {}
        for seed, seconds in zip(own['seeds'], own['seconds']):
            if seconds is not None and then.get(seed) is not None:
                found[own['kind']].append((then[seed], seconds))
                found['all'].append((then[seed], seconds))
    return found


def main():
    of = {0: ['grpo-measure-1', 'grpo-measure-2', 'grpo-more-start'], 3: ['grpo-measure-3'], 5: ['grpo-measure-5', 'grpo-measure-5b']}
    for name in ('grpo2-measure-*', 'grpo2-more-*'):
        for folder in P.glob(name):
            of.setdefault(int(folder.name.split('-')[2]), []).append(folder.name)
    lines = []
    for update, folders in sorted(of.items()):
        folders = [f for f in sorted(folders) if (P / f / 'attempts/CLOSED').exists()]
        if any('measure' in f for f in folders):  # Never a line with pushes and views alone.
            lines.append(line(update, folders))
    part = OUT.with_suffix('.part')
    part.write_text(''.join(json.dumps(own) + '\n' for own in lines))
    part.replace(OUT)
    for own in lines:
        old = {k: c for k, c in own['counts'].items() if 'push' not in k and 'view' not in k}
        print(own['update'], sum(c['successes'] for c in old.values()), 'of', sum(c['episodes'] for c in old.values()), '| seconds of successes', {k: (c['success_s'], f"{c['successes']}/{c['episodes']}") for k, c in own['counts'].items()})
        if own['update']:
            print('    won before RL and now, same start and seed: n, seconds before -> now (change, 95% range of it)', {k: (len(v), round(float(np.mean([a for a, _ in v])), 2), round(float(np.mean([b for _, b in v])), 2), round(float(np.mean([b - a for a, b in v])), 2), round(1.96 * float(np.std([b - a for a, b in v], ddof=1)) / len(v) ** .5, 2) if len(v) > 1 else None) for k, v in both(lines[0], own).items()})


if __name__ == '__main__':
    main()
