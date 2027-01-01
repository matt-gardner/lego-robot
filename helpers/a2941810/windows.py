"""The learning curve by START order (coordinator, Jan 1 00:20Z): successes end early and failures run to the end, so windows by finishing order look too good after every start. A window is 45 plays begun one after the other in one process of the trainer, counted only when all are through; those cut off by a restart never count.
CPU. usage: windows.py OUT [SIZE]     prints every complete window and writes OUT/windows.jsonl anew (rows of loop_look.py are kept there)"""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from play_groups import group_of

W, L = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'loop'


def main():
    out, size = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 45
    plays = []
    for line in map(json.loads, (L / 'plays/attempts.jsonl').read_text().splitlines()):
        name = re.fullmatch(r'r(\d+)-s(\d+)-(\d+)', line['attempt'])
        if name:
            plays.append((int(name[3]), int(name[2]), line))
    plays.sort(key=lambda x: (x[0], x[1]))
    runs, last = [], 10 ** 9
    for began, count, line in plays:  # The count begins at 1 in every process.
        if count <= last and (not runs or count in runs[-1] or began - max(b for b, _ in runs[-1].values()) > 0 and count < min(runs[-1])):
            runs.append({})
        if count in runs[-1]:
            runs.append({})
        runs[-1][count], last = (began, line), count
    done = {(row['run'], row['window']): row for row in map(json.loads, (out / 'windows.jsonl').read_text().splitlines())} if (out / 'windows.jsonl').exists() else {}
    for number, run in enumerate(runs):
        first = min(b for b, _ in run.values())
        for window in range(max(run) // size + 1):
            wanted = range(window * size + 1, (window + 1) * size + 1)
            own = [run[k][1] for k in wanted if k in run]
            if len(own) < size:
                print(f'run of {first}, window {window + 1}: {len(own)} of {size} through, not counted')
                continue
            if (first, window + 1) in done:
                continue
            folder = Path('/tmp') / f'a294-window-{first}-{window + 1}'
            folder.mkdir(exist_ok=True)
            for kind in ('motion', 'decisions'):
                if not (folder / kind).exists():
                    (folder / kind).symlink_to(L / 'plays' / kind)
            (folder / 'attempts.jsonl').write_text(''.join(json.dumps(dict(line, round=-1)) + '\n' for line in own))
            by = defaultdict(lambda: [0, 0])
            for line in own:
                kind = group_of(line)
                by[kind][0] += bool(line['success'])
                by[kind][1] += 1
            row = dict(run=first, window=window + 1, round=-1, steps=[own[0].get('step'), own[-1].get('step')], success=by)
            (folder / 'log.jsonl').unlink(missing_ok=True)
            subprocess.run([sys.executable, '-W', 'ignore', str(W / 'loop_look.py'), str(folder), str(folder / 'log.jsonl'), json.dumps(row)], check=True, capture_output=True)
            done[first, window + 1] = json.loads((folder / 'log.jsonl').read_text().splitlines()[-1])
            (out / 'windows.jsonl').write_text(''.join(json.dumps(r) + '\n' for _, r in sorted(done.items())))
    for _, row in sorted(done.items()):
        c = row['commands']
        first = {k: f"{c[k].get('held_at_first_try')} of {c[k]['played']}" for k in ('grasp', 'place', 'far', 'piece') if k in c}
        print(f"run {row['run']}, window {row['window']}, steps {row['steps']}: {row['success']} | held at first try {first} | wrist over 30 askew {[(k, c[k].get('wrist_over_30_askew'), c[k].get('wrist_known')) for k in first]} | before the first closing {row.get('way_in')} | pieces also in lessons {row.get('pieces_also_in_lessons')}")


if __name__ == '__main__':
    main()
