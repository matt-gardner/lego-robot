"""The second fixed test: pushes and views, beside the 39 tasks of grpo-measure-1 and never counted with them (262ce8a1, Jan 2 01:1xZ). Ten pushes and six views, half from rest, half late, four tries each.
Only ask-only piles: neither corrections nor RL ever use them (RL takes its starts by rl_grpo_lists.fine). None barred, standard, far-test or held. Late ones as RL's own levels: 2.5 s before the last stroke of a push, 1.5 s before the hold of a view.
usage: rl_fixed_more.py FOLDER      below other-commands; writes STARTS.json and TASKS.txt once"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from rl_grpo_lists import P, ask_only, barred, pile_of
from so101.grpo_starts import StartRule, Starts
from so101.trajectory_data import load_trajectory


def never_taught():
    """Recordings of pushes and views on ask-only piles that no ordinary lesson uses; first those on piles no lesson shows at all."""
    from so101.sft_view import SftView, current

    data, taught, piles = Path(os.environ['LEGO_ROOT']) / 'data', set(), set()
    for folder in (data / 'sft-audited-20261226', data / 'sft'):
        report = SftView(folder / 'revisions' / current(folder) if (folder / 'revisions').exists() else folder).report
        taught |= {report['segments'][key]['trajectory'] for key in report['train_segments']}
    piles, never, rows = {t.split('/')[0] for t in taught}, barred(), []
    for file in sorted((data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        name = f'{file.parts[-3]}/{file.parts[-2]}'
        if not ask_only(file.parts[-3]) or file.parts[-3] in never or name in taught:
            continue
        doc = json.loads(file.read_text())
        command = doc['command']
        if command['phrase'] in ('push', 'view') and not doc.get('correction'):
            goal = [float(v) for v in load_trajectory(file.parent).command['goal_xy']] if command['phrase'] == 'push' else None
            rows.append(dict(name=f"{command['phrase']}-{file.parts[-3][5:]}-{file.parts[-2][5:13]}", command=command['phrase'], trajectory=name, recording_id=doc['recording_id'], target=command['target_index'], goal=goal,
                             pieces=len(load_trajectory(file.parent).parts), use='training', source='fixed test, never taught', recordings='other-commands/rl-starts-1/data', pile_taught=file.parts[-3] in piles))
    return rows


def main(folder):
    folder, rng, data = P / 'other-commands' / folder, np.random.default_rng(12), P / 'other-commands/rl-starts-1/data/trajectories'
    assert not (folder / 'STARTS.json').exists(), 'fixed once'
    rows = never_taught()
    print('to choose from', Counter((r['command'], 'pile in lessons' if r['pile_taught'] else 'pile in no lesson') for r in rows), 'piles', len({pile_of(r) for r in rows}))
    for r in rows:  # The server and the renderer read them here.
        link = data / r['trajectory']
        if not link.exists():
            link.parent.mkdir(exist_ok=True)
            link.symlink_to(Path('../../../../../data/trajectories') / r['trajectory'])
    starts, used, fixed = Starts(lambda r: load_trajectory(data / r['trajectory']), None), set(), []
    for command, count, level in (('push', 10, 2.5), ('view', 6, 1.5)):
        own, found = [r for r in rows if r['command'] == command], []
        for i in sorted(rng.permutation(len(own)), key=lambda i: own[i]['pile_taught']):
            r = own[i]
            if len(found) == count:
                break
            if pile_of(r) in used:
                continue
            row = {k: v for k, v in r.items() if k not in ('limit_s', 'seed', 'number')} | dict(name=f"fix-{r['name']}_rest", kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), before_s=4.5)
            if len(found) >= count // 2:
                late = starts._from(dict(row, name=f"fix-{r['name']}"), StartRule().levels.index(level))
                if late is None:
                    continue
                row = {k: v for k, v in late.items() if k != 'base'}
            used.add(pile_of(r))
            found.append(row)
        assert len(found) == count
        fixed += found
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'STARTS.json').write_text(json.dumps([dict(row, number=n, seed=660000 + 10 * i + n) for n in range(4) for i, row in enumerate(fixed)]))
    (folder / 'TASKS.txt').write_text(''.join(f"{r['name']}\t{r['trajectory']}\n" for r in fixed))
    for r in fixed:
        print(r['name'], r['trajectory'], r['pieces'], 'pieces', r['late'])


if __name__ == '__main__':
    main(sys.argv[1])
