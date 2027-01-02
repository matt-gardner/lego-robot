"""The starts of grpo-2 (262ce8a1, Jan 1 21:36Z): all training starts there are, so that no update repeats one while new ones last. Made anew at every start of the trainer (grpo2-options.sh).
As many an update as configs/grpo-2.toml says, in tens of the same kinds (20 from update 29 or 30 on, Matt: "Double the number of tasks per round").
Before update 26, ten an update: eight places and two grasps (see below; until update 19: five from rest, five from a kept state), each to begin where its kind's level says (rl_levels.py).
Two of the ten are starts that came back mixed before (1-7 of 8), those nearest to 4 of 8 first, each at most once in 15 updates; they get a name of their own (again-UPDATE-...), since the trainer plays what was played least first.
Training piles only, by the rules of rl_grpo_lists.py; no pile of the 40 fixed tasks; no pile twice in one update.
usage: rl_grpo2_lists.py LIST.json NEXT-UPDATE [count]      count: only says what there is"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys
import tomllib

import numpy as np

from loop_play import told
from play_groups import group_of
from rl_grpo_lists import P, W, ask_only, barred, pile_of

TENS, odd = divmod(tomllib.loads((Path(os.environ['CODES']) / os.environ.get('GRPO2_CHECKOUT', 'run-main') / 'configs/grpo-2.toml').read_text())['starts'], 10)  # An update's starts, in tens of the same kinds.
assert TENS and not odd, 'the list is made of tens'
RUNS, AHEAD, REST = [Path(os.environ['LEGO_ROOT']) / 'outputs' / n / 'log.jsonl' for n in ('grpo-2', 'grpo-1')], 45, 15
def bare(name):
    """The task's own name: without again-UPDATE-of- and without the starting point (rl_levels.py). Only signs the play server takes in a file name: '~' ended the run after update 12."""
    return re.sub(r'_\d-\ds$', '', name.split('-of-', 1)[1] if name.startswith('again-') else name)


def own(row, known={}):
    """Whether the recording does this very task, so that it can begin on the way to the grip. Others lend only their scene: 'retold'."""
    if row['name'] not in known:
        doc = json.loads((P / 'other-commands/rl-starts-1/data/trajectories' / row['trajectory'] / 'trajectory.json').read_text())
        known[row['name']] = doc['command']['phrase'] == row['command'] and doc['command']['target_index'] == row['target'] and 'start only' not in json.dumps(doc.get('correction', {}))
    return known[row['name']]


def pools():
    fixed = {pile_of(r) for r in json.loads((P / 'other-commands/grpo-measure-1/STARTS.json').read_text())}
    never, skip = barred() | fixed, set((W / 'loop-skip.txt').read_text().split())
    said = json.loads((W / 'servers/rl-24-rc6/starts.json').read_text())
    refused = {bare(name) for name, answer in said.items() if answer.startswith('refused: NotReproduced') or answer.startswith('refused: Refused')}  # It would refuse them again.
    fine = lambda r: r.get('use') == 'training' and pile_of(r) not in never and not ask_only(pile_of(r)) and r['name'] not in skip and f"rl-{r['name'].removesuffix('_rest')}_rest" not in refused
    whole = lambda r: dict(r, name=f"rl-{r['name'].removesuffix('_rest')}_rest", kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), before_s=r.get('before_s', 4.5) if r['kind'] == 'whole' else 4.5, limit_s=30.)
    of, seen = defaultdict(dict), set()
    for file in sorted((P / 'loop/tasks').glob('*.json')):
        for r in json.loads(file.read_text()):
            if r['command'] in ('place', 'grasp') and fine(r):
                key = f'rest {group_of(r)}'
                of[key][whole(r)['name']] = whole(r)
    for r in json.loads((W / 'rl-starts-mixed.json').read_text()):
        if r['command'] in ('push', 'view') and r.get('part') is None and fine(r):  # Each task once; with the recording's own time limit, as they have always been played.
            row = {k: v for k, v in whole(r).items() if k != 'limit_s'}
            if (r['trajectory'], r['target']) not in seen and (P / 'other-commands/rl-starts-1/data/trajectories' / r['trajectory'] / 'motion.npz').exists():
                seen.add((r['trajectory'], r['target']))
                of[f"rest {r['command']}"][row['name']] = row
        if r['command'] in ('grasp', 'place') and r.get('part') is None and fine(r):
            of[f"rest {r['command']}"].setdefault(whole(r)['name'], whole(r))
            if 1.4 <= r.get('before_s', 0) <= 3.6 and r['late']['phase'] in ('close', 'transport'):
                key = 'kept grasp' if r['command'] == 'grasp' else 'kept close' if r['late']['phase'] == 'close' else 'kept carry'
                of[key][f"rl-{r['name']}"] = dict(r, name=f"rl-{r['name']}", limit_s=30.)
    return of


def main():
    of, next_update, recordings = pools(), int(sys.argv[2]), P / 'other-commands/rl-starts-1/data'
    log = {}
    for file in RUNS:
        for row in map(json.loads, file.read_text().splitlines()) if file.exists() else ():
            log.setdefault(row['update'], row)
    won = defaultdict(list)
    for update, row in sorted(log.items()):
        for name, _, good, tries in row['start_s']['each']:
            won[bare(name)].append((update, good, tries))
    every = {name: row for own in of.values() for name, row in own.items()}
    fresh = {key: [n for n in own if n not in won] for key, own in of.items()}
    print('distinct starts', len(every), {k: len(v) for k, v in sorted(of.items())}, '| never played by GRPO', {k: len(v) for k, v in sorted(fresh.items())})
    a = {'rest place': 1.5, 'rest piece': 1.5, 'rest far': 1.5, 'rest grasp': 1, 'rest push': 1.5, 'rest view': 1}  # New ones an update.
    print('updates until a kind has no new one left (two of ten are repeats on purpose):', {k: round(len(fresh[k]) / v / TENS) for k, v in a.items()})
    if sys.argv[3:] == ['count']:
        return
    rng = np.random.default_rng(1000 + next_update)
    fresh = {k: [v[i] for i in rng.permutation(len(v))] for k, v in fresh.items()}
    oldest = {k: sorted((n for n in of[k] if n in won), key=lambda n: won[n][-1][0]) for k in of}  # Once new ones are used up.
    mixed = lambda rest: sorted((n for n, w in won.items() if n in every and (every[n]['kind'] == 'whole') == rest and 0 < w[-1][1] < w[-1][2]), key=lambda n: (abs(w_share(won[n])), rng.random()))
    w_share = lambda w: w[-1][1] / w[-1][2] - .5
    back, last, rows = {True: mixed(True), False: mixed(False)}, {n: w[-1][0] for n, w in won.items()}, []
    for k in range(AHEAD * TENS):  # Tens; an update is one or more of them, and no pile twice in it.
        update = next_update + k // TENS
        used = set() if k % TENS == 0 else used

        def take(pool, name_of=lambda n: n):
            for name in pool:
                if pile_of(every[name]) not in used and own(every[name]):
                    pool.remove(name)
                    used.add(pile_of(every[name]))
                    return dict(every[name], name=name_of(name))

        # Six places, two each ordinary / piece far / goal far, two pushes, a grasp and a view (262ce8a1, Jan 2 01:1xZ, from Matt's "Why is there no push in training?"). Each row is given as it begins from rest; from where it really begins the trainer decides (so101.grpo_starts).
        # Two of the ten are repeats of mixed ones: one of the six places, of the kind whose turn it is, and a push in every other update, else a second place.
        kinds, chosen = ['rest piece', 'rest far', 'rest push', 'rest place', 'rest grasp', 'rest piece', 'rest far', 'rest push', 'rest place', 'rest view'], []
        places = [i for i, kind in enumerate(kinds) if kind in ('rest piece', 'rest far', 'rest place')]
        repeats = {places[k % 6], kinds.index('rest push') if k % 2 else places[(k + 2) % 6]}
        for i, kind in enumerate(kinds):
            pool = [n for n in back[True] if n in of[kind] and update - last.get(n, -99) >= REST] if i in repeats else []
            again = take(pool, lambda n: f'again-{update}-of-{n}')
            if again:
                back[True].remove(bare(again['name']))
            chosen.append(again or take(fresh[kind]) or take(oldest[kind], lambda n: f'again-{update}-of-{n}'))
        rows += chosen
    assert all(rows) and len(rows) == 10 * TENS * AHEAD, 'an update that lacks starts'
    assert all(len({pile_of(r) for r in rows[i:i + 10 * TENS]}) == 10 * TENS for i in range(0, len(rows), 10 * TENS)), 'a pile twice in an update'
    rows = [told(r, recordings) for r in rows]
    assert len({r['name'] for r in rows}) == len(rows) and not {pile_of(r) for r in rows} & barred()
    from so101.episode_client import _name
    assert all(_name(r['name']) for r in rows), 'a name the server refuses'
    Path(sys.argv[1] + '.part').write_text(json.dumps(rows))
    Path(sys.argv[1] + '.part').replace(sys.argv[1])
    print(len(rows), 'starts for updates', next_update, 'to', next_update + AHEAD - 1, '|', sum(r['name'].startswith('again-') for r in rows), 'again |', dict(Counter(('rest ' + group_of(r) if r['kind'] == 'whole' else 'kept ' + r['command']) for r in rows)))


if __name__ == '__main__':
    main()
