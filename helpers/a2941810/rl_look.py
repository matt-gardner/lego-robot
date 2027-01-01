"""For the page on RL: what do the saved tries of rl-sft-2 reward? Values as rl_sft.py gives them; from motion: when the hand arrives, whether it is stuck, when it closes. CPU. usage: rl_look.py"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

W, ROOT, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

O, DATA = ROOT / 'outputs/rl-sft-2/attempts', P / 'other-commands/rl-starts-1/data/trajectories'
rows = [json.loads(line) for line in (O / 'attempts.jsonl').read_text().splitlines()]
groups = defaultdict(list)
for r in rows:
    groups[r['repeat'], r['start'], r['attempt'].rsplit('-', 1)[-1]].append(r)
print(len(rows), 'tries', len(groups), 'groups', Counter(len(g) for g in groups.values()))


def wobble(r):
    """Roughness as the run measures it is not stored for each try; the time part alone is used here (weight .7 of .5)."""
    return 0.


sums, every = defaultdict(list), []
for g in groups.values():
    won = np.array([bool(r['success']) for r in g], float)
    share = won.mean()
    value = np.zeros(len(g))
    kind = 'mixed' if 0 < share < 1 else 'all succeeded' if share else 'all failed'
    if kind == 'mixed':
        value = (won - share) / won.std()
    if won.sum() > 1:
        took = np.array([r['outcome']['episode_s'] for r in g])
        k = won > 0
        gain = np.clip((took[k].mean() - took[k]) / took[k].mean(), -1, 1)
        value[k] += .5 * .7 * (gain - gain.mean())
    for r, v in zip(g, value):
        every.append(dict(r, value=float(v), kind_of=kind, share=share))
    sums[kind].append(share)
print({k: (len(v), round(float(np.mean(v)), 2)) for k, v in sums.items()})
for kind in ('mixed', 'all succeeded'):
    own = [r for r in every if r['kind_of'] == kind]
    for ok in (True, False):
        some = [r for r in own if bool(r['success']) == ok]
        if some:
            v, n = np.array([r['value'] for r in some]), np.array([r['decisions'] for r in some])
            print(f"{kind:14} {'success' if ok else 'failure'} {len(some):4} value mean {v.mean():+.2f} lowest {v.min():+.2f} highest {v.max():+.2f} | below zero {np.mean(v < 0):.0%} | decisions mean {n.mean():.1f} | share of sum |value|*decisions {np.sum(abs(v) * n) / sum(abs(r['value']) * r['decisions'] for r in every if r['value']):.0%} | of sum value^2*decisions {np.sum(v ** 2 * n) / sum(r['value'] ** 2 * r['decisions'] for r in every if r['value']):.0%}")
# Grasps: arriving, stuck, closing.
cache, looked = {}, []
for r in every:
    if r['command'] != 'grasp':
        continue
    if r['trajectory'] not in cache:
        t = load_trajectory(DATA / r['trajectory'])
        close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
        joints = np.asarray(t['tick_joint_positions_rad']) if 'tick_joint_positions_rad' in t else np.asarray(t['requested_joint_targets_rad'])
        cache[r['trajectory']] = robot_of(t), t.doc['control_dt_s'], close, joints[close]
    robot, dt, close, at = cache[r['trajectory']]
    m = np.load(O / 'motion' / f"{r['attempt']}.npz")
    q, asked, start = m['tick_joint_positions_rad'], m['requested_joint_targets_rad'], int(r['outcome']['late_start']['tick'])
    spot, ks = robot.hand(at) * 1e3, np.arange(start, len(asked), 50)
    real, told = (np.array([robot.hand(x[k]) for k in ks]) * 1e3 for x in (q, asked))
    off = real - spot
    near = (np.linalg.norm(off[:, :2], axis=1) < 40) & (off[:, 2] < 60)
    if not near.any():
        looked.append(dict(r, arrives=None, wait=None, stuck=None, standing=0., timed=len(ks) * 50 * dt))
        continue
    a, jaw = int(np.argmax(near)), None
    jaw = asked[ks[a:], 5]
    shut = np.flatnonzero(jaw < np.maximum.accumulate(jaw) - .15)
    end = a + (int(shut[0]) if len(shut) else len(jaw))
    still = np.linalg.norm(np.diff(real[a:end + 1], axis=0), axis=1) / (50 * dt) < 20 if end > a + 1 else np.zeros(0, bool)
    touch = [(int(k), bool(f)) for k, f in r['outcome']['touches']['rows']] if 'touches' in r['outcome'] else []
    low = (real - told)[a:end, 2][:len(still)][still]
    on = [next((f for k, f in reversed(touch) if k <= ks[a + i]), False) for i in np.flatnonzero(still)]
    long = still.sum() * 50 * dt
    looked.append(dict(r, arrives=a * 50 * dt, wait=(end - a) * 50 * dt if len(shut) else None, never=not len(shut), stuck=bool(long >= 2 and len(low) and np.median(low) > 5 and np.mean(on) > .5), standing=long, timed=len(ks) * 50 * dt))
rest = lambda r: r['start'].endswith('_rest')
for name, own in (('grasps, all mixed groups', [r for r in looked if r['kind_of'] == 'mixed']), ('  of them from rest', [r for r in looked if r['kind_of'] == 'mixed' and rest(r)])):
    for ok in (True, False):
        some = [r for r in own if bool(r['success']) == ok]
        w = [r['wait'] for r in some if r['wait'] is not None]
        print(f"{name:26} {'success' if ok else 'failure'} {len(some):4} | closes after arriving, median {np.median(w) if w else float('nan'):.1f} s | never closes {np.mean([bool(r.get('never')) for r in some]):.0%} | never near {np.mean([r['arrives'] is None for r in some]):.0%} | stuck {np.mean([bool(r['stuck']) for r in some]):.0%} | share of its time standing {np.sum([r['standing'] for r in some]) / np.sum([r['timed'] for r in some]):.0%}")
# Within one group: does the later closing try do better?
pairs = Counter()
by = defaultdict(list)
for r in looked:
    if r['kind_of'] == 'mixed' and r['wait'] is not None:
        by[r['repeat'], r['start'], r['attempt'].rsplit('-', 1)[-1]].append(r)
for g in by.values():
    for a in g:
        for b in g:
            if a['success'] and not b['success'] and a['wait'] != b['wait']:
                pairs['success closed earlier' if a['wait'] < b['wait'] else 'success closed later'] += 1
print('pairs of a success and a failure from one start, both closed:', dict(pairs))
stuck = [r for r in looked if r['stuck']]
print('stuck tries', len(stuck), 'succeeded', sum(bool(r['success']) for r in stuck), '| mean value in mixed groups', round(float(np.mean([r['value'] for r in stuck if r['kind_of'] == 'mixed'])), 2))
wobbles = [r for r in every if r['kind_of'] == 'all succeeded']
print('tries that succeeded, value below zero (made less likely):', sum(bool(r['success']) and r['value'] < 0 for r in every), 'of', sum(bool(r['success']) for r in every))
print('groups a cycle', len(groups) / len({r['repeat'] for r in rows}), '| chance of the same task twice', Counter(Counter(k[1] for k in groups).values()))
