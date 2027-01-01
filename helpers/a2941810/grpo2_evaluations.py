"""outputs/grpo-2/evaluations.jsonl for the dashboard (262ce8a1, Jan 1 22:5xZ): one line a measurement of the fixed tasks, measurements of the same weights added up. Made anew from the plays each time; only closed measurements count.
{"update": N, "at": ISO time the last one ended, "counts": {KIND: {"successes": n, "episodes": m}}}. Updates 0, 3 and 5 are grpo-1's (weights before it, after its cycles 3 and 5). usage: grpo2_evaluations.py"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from play_groups import group_of

P, OUT = Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(os.environ['LEGO_ROOT']) / 'outputs/grpo-2/evaluations.jsonl'
REST = dict(grasp='grasp from rest', place='place from rest', far='place, far goal, from rest', piece='far piece, from rest')
HALF = dict(grasp='grasp, half done', place='place, half done')


def main():
    of = {0: ['grpo-measure-1', 'grpo-measure-2'], 3: ['grpo-measure-3'], 5: ['grpo-measure-5', 'grpo-measure-5b']}
    for folder in P.glob('grpo2-measure-*'):
        of.setdefault(int(folder.name.split('-')[2]), []).append(folder.name)
    lines = []
    for update, folders in sorted(of.items()):
        folders = [f for f in sorted(folders) if (P / f / 'attempts/CLOSED').exists()]
        if not folders:
            continue
        counts = {kind: dict(successes=0, episodes=0) for kind in [*REST.values(), *HALF.values()]}
        for folder in folders:
            for row in map(json.loads, (P / folder / 'attempts/attempts.jsonl').read_text().splitlines()):
                if row.get('success') is not None:
                    kind = counts[REST[group_of(row)] if row['test_kind'] == 'whole' else HALF[row['command']]]
                    kind['successes'] += bool(row['success'])
                    kind['episodes'] += 1
        at = datetime.fromtimestamp(max((P / f / 'attempts/CLOSED').stat().st_mtime for f in folders), timezone.utc).isoformat(timespec='seconds')
        lines.append(json.dumps(dict(update=update, at=at, counts=counts)))
        print(update, folders, sum(c['successes'] for c in counts.values()), 'of', sum(c['episodes'] for c in counts.values()))
    part = OUT.with_suffix('.part')
    part.write_text('\n'.join(lines) + '\n')
    part.replace(OUT)


if __name__ == '__main__':
    main()
