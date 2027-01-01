"""The next round of starts, for the weights in use: training piles only, each once, and only recordings not started from before (every pile under 40 pieces has been used already, so other targets on known piles); all commands; mostly from rest, the others from about the third decision on.
usage: next_round.py OUT COUNT FIRST_PLACE      CPU only; writes OUT/starts.json"""
import json, os, sys
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np
W = Path(__file__).parent; sys.path[:0] = ['/Users/matt/lego-robot-rl-main/src']
from so101.demo_recorder import DT
from so101.policy_trial import start_tick
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory
out, count, first_place = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); data = Path(os.environ['LEGO_ROOT']) / 'data'
report = SftView(data / 'sft/revisions' / current(data / 'sft')).report; held = {report['segments'][k]['trajectory'] for k in report['validation_segments']}
blocked = {r['pile_sha256'] for r in report['reserved_entries']} | {r['pile_sha256'] for r in report['recordings'].values() if r['trajectory'] in held} | set(report.get('validation_piles', {}).values()) | set(upcoming_piles(data / 'sft').values())
names = {n.split('/')[0] for n in held} | set(report.get('validation_piles', {})) | set(upcoming_piles(data / 'sft'))
used = {r['trajectory'] for f in ('rollouts-1/starts.json', 'rollouts-1/starts-first.json', 'rollouts-2/starts.json', 'rollouts-k/starts.json') if (W / f).exists() for r in json.loads((W / f).read_text())}
P = Path('/Users/matt/data/dockyard/lego-planner-takeover'); used |= {json.loads(l)['trajectory'] for f in P.glob('attempts-*/attempts.jsonl') for l in open(f)}
rng, by = np.random.default_rng(20261227), defaultdict(list)
for r in report['recordings'].values():
    if r['trajectory'] not in held and r['pile_sha256'] not in blocked and r['trajectory'].split('/')[0] not in names and r['trajectory'] not in used: by[r['command']].append(r['trajectory'])
print('free piles', len({n.split('/')[0] for v in by.values() for n in v}), 'used before', len(used), {c: len({n.split('/')[0] for n in v}) for c, v in by.items()}, flush=True)
queue = {c: deque(v[i] for i in rng.permutation(len(v))) for c, v in ((c, sorted(v)) for c, v in by.items())}; rows, taken, refused = [], set(), Counter()
TURN = ('grasp', 'place', 'grasp', 'push', 'grasp', 'place', 'push', 'view')  # Shares as in the training mix, a little more place.


def start(name, late):
    t = load_trajectory(data / 'trajectories' / name)
    if len(t.parts) >= 40 or not (t.doc.get('engine') or {}).get('settings'): return None
    phases, ticks = t['tick_phase'], t.observation_ticks; first = int(ticks[np.searchsorted(ticks, round(.5 / DT) + 1)]); last = len(phases) - 1
    # Two decisions are a second; the work itself must still lie ahead for a good part of them.
    tick = first if not late else int(ticks[np.searchsorted(ticks, rng.uniform(first + 1. / DT, max(first + 1.2 / DT, first + .7 * (last - first))))]); begin = tick
    while begin and phases[begin - 1] == phases[tick]: begin -= 1
    found = dict(phase=str(phases[tick]), offset_s=round((tick - begin) * DT, 4), occurrence=sum(1 for k in range(begin) if phases[k] == phases[tick] and (k == 0 or phases[k - 1] != phases[k])))
    try:
        if start_tick(t, **found) != tick: return None
    except ValueError: return None
    return t, found, tick * DT, (last - tick) * DT


for n in range(count):
    command, late, own = TURN[n % 8], n % 8 >= 4 and (n // 8) % 5 < 3, queue[TURN[n % 8]]  # Three in ten start late.
    while own:
        name = own.popleft()
        if name.split('/')[0] in taken: continue
        if (got := start(name, late)) is None: refused[command] += 1; continue
        t, found, at, left = got; taken.add(name.split('/')[0]); place = first_place + n
        rows.append(dict(name=f'n{place:03}a', place=place, command=command, kind='late' if late else 'whole', phase=found['phase'], start_s=at, recording_left_s=left, beside_mm=0, trajectory=name, recording_id=t.doc['recording_id'], late=found, pieces=len(t.parts), target=t.command['target_index'])); break
out.mkdir(parents=True, exist_ok=True); (out / 'starts.json').write_text(json.dumps(rows, indent=1))
print(len(rows), 'starts on', len(taken), 'piles', Counter((r['command'], r['kind']) for r in rows).most_common(), 'unusable', dict(refused), 'late phases', Counter(r['phase'] for r in rows if r['kind'] == 'late').most_common())
