"""The two lists of the GRPO trial (Matt, Jan 1 16:56Z; mix: 262ce8a1): RL starts, and 40 fixed tasks that RL never plays. Half from rest, of these a third each ordinary / piece far / goal far; half from kept states 1.5-2.5 s before.
Training piles only: none barred, held, far-test, standard, ask-only, 0305, 0798; no pile in both lists. usage: rl_grpo_lists.py RL-LIST FIXED-FOLDER [check]"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from loop_play import told
from play_groups import group_of

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER'])
ask_only = lambda pile: int(sha256(pile.encode()).hexdigest(), 16) % 5 == 0 or int(pile.split('_')[1]) >= 5001
pile_of = lambda row: row['trajectory'].split('/')[0]


def barred():
    own = {pile_of(row) for d in (P / 'other-commands').glob('standard-*') for f in [d / 'STARTS.json'] if f.exists() for row in json.loads(f.read_text())}
    own |= {pile_of(row) for f in (P / 'other-commands').glob('fresh-*/STARTS*.json') for row in json.loads(f.read_text())}
    return own | set(json.loads((W / 'barred-piles.json').read_text())['barred']) | set(json.loads((W / 'far-test.json').read_text())['piles']) | set(json.loads((W / 'held-sets.json').read_text())['piles']) | {'pile_0305', 'pile_0798'}


def main():
    rng, never, recordings = np.random.default_rng(11), barred(), P / 'other-commands/rl-starts-1/data'
    skip = set((W / 'loop-skip.txt').read_text().split())
    played = {row['start']: bool(row['success']) for row in map(json.loads, (P / 'loop/plays/attempts.jsonl').read_text().splitlines())}
    fine = lambda row: row.get('use') == 'training' and pile_of(row) not in never and not ask_only(pile_of(row)) and row['name'] not in skip
    fresh, seen = {}, {}
    for file in sorted((P / 'loop/tasks').glob('*.json')):
        for row in json.loads(file.read_text()):
            if row['command'] == 'place' and fine(row):
                (seen if row['name'] in played else fresh).setdefault(group_of(row), {})[row['name']] = row
    late = [row for row in json.loads((W / 'rl-starts-mixed.json').read_text()) if row['command'] in ('grasp', 'place') and row.get('part') is None and fine(row) and 1.4 <= row.get('before_s', 0) <= 3.6]
    grasps = [row for row in json.loads((W / 'rl-starts-mixed.json').read_text()) if row['command'] == 'grasp' and fine(row)]
    lates = dict(grasp=[r for r in late if r['command'] == 'grasp'], close=[r for r in late if r['command'] == 'place' and r['late']['phase'] == 'close'], carry=[r for r in late if r['command'] == 'place' and r['late']['phase'] == 'transport'])

    def whole(row, prefix):
        return dict(row, name=f"{prefix}-{row['name'].removesuffix('_rest')}_rest", kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), before_s=row.get('before_s', 4.5) if row['kind'] == 'whole' else 4.5, limit_s=30.)

    def take(pool, count, used, once):
        """``count`` rows; each pile at most once in a list where possible, and never a pile of ``once``."""
        out, pool = [], [pool[i] for i in rng.permutation(len(pool))]
        for row in pool:
            if len(out) == count:
                break
            if pile_of(row) not in used and pile_of(row) not in once:
                used.add(pile_of(row))
                out.append(row)
        assert len(out) == count, (len(out), count)
        return out

    used = set()
    fixed = [whole(r, 'fix') for r in [*take(grasps, 3, used, ()), *take(list(fresh['place'].values()), 4, used, ()), *take(list(fresh['piece'].values()), 7, used, ()), *take(list(fresh['far'].values()), 6, used, ())]]
    fixed += [dict(r, name=f"fix-{r['name']}", limit_s=30.) for r in [*take(lates['grasp'], 10, used, ()), *take(lates['close'], 6, used, ()), *take(lates['carry'], 4, used, ())]]
    rows, mine, cycles = [], set(), 8
    won = lambda group, good: [r for n, r in seen[group].items() if played[n] == good]
    pools = {}
    for group, each in (('place', 2), ('piece', 3), ('far', 3)):  # Two to solved ones, one to failed: more groups are mixed.
        good = take(won(group, True), each * cycles - each * cycles // 3, mine, used)
        bad = take(won(group, False), each * cycles // 3, mine, used)
        both = good + bad
        pools[group] = [whole(both[i], 'rl') for i in rng.permutation(len(both))]
    pools['grasp rest'] = [whole(r, 'rl') for r in take(grasps, 2 * cycles, mine, used)]
    for key, each in (('grasp', 5), ('close', 3), ('carry', 2)):
        pools[key] = [dict(r, name=f"rl-{r['name']}", limit_s=30.) for r in take(lates[key], each * cycles, mine, used)]
    for k in range(cycles):  # Every 20 lines are one cycle's mix.
        for key, each in (('place', 2), ('grasp rest', 2), ('piece', 3), ('far', 3), ('grasp', 5), ('close', 3), ('carry', 2)):
            rows += pools[key][k * each:(k + 1) * each]
    rows, fixed = [told(r, recordings) for r in rows], [told(r, recordings) for r in fixed]
    assert not {pile_of(r) for r in rows} & {pile_of(r) for r in fixed} and not {pile_of(r) for r in rows + fixed} & never and len({r['name'] for r in rows + fixed}) == len(rows + fixed)
    tries = [dict(row, number=n, seed=650000 + 10 * i + n) for n in range(4) for i, row in enumerate(fixed)]
    for name, own in (('RL', rows), ('FIXED', fixed)):
        print(name, len(own), Counter((('rest ' + group_of(r)) if r['kind'] == 'whole' else f"{r['command']} from {r['late']['phase']}") for r in own), 'pieces, median', np.median([r['pieces'] for r in own]))
    if sys.argv[3:] != ['check']:
        Path(sys.argv[1]).write_text(json.dumps(rows))
        folder = Path(sys.argv[2])
        folder.mkdir(exist_ok=True)
        (folder / 'STARTS.json').write_text(json.dumps(tries))
        (folder / 'TASKS.txt').write_text(''.join(f"{r['name']}\t{r['trajectory']}\n" for r in fixed))


if __name__ == '__main__':
    main()
