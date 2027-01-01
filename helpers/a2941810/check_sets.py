"""Every correction set against the CURRENT lists on App Storage, before anything is proposed. CPU only. usage: check_sets.py [--moves] SET...   (paths, or names below the planner's corrections folder)
Training sets must share no pile, by name or hash, with held, validation, reserved, upcoming or evaluation piles; evaluation sets must lie wholly on reserved ones.
--moves: how far hand and jaw go in the first 0.5 s after the decision, from hands that stand still there."""
from collections import Counter
import json, os, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
import numpy as np
from so101.off_path import robot_of
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory
D, P, W = Path(os.environ['LEGO_ROOT']) / 'data', Path('/Users/matt/data/dockyard/lego-planner-takeover/corrections'), Path(__file__).parent
moves = '--moves' in sys.argv; name = current(D / 'sft'); v = SftView(D / 'sft/revisions' / name).report
held = {v['segments'][k]['trajectory'].split('/')[0] for k in v['validation_segments']}; heldsha = {r['pile_sha256'] for r in v['recordings'].values() if r['trajectory'].split('/')[0] in held}
val, up = v['validation_piles'], upcoming_piles(D / 'sft'); res = {x['pile_sha256'] for x in v['reserved_entries']}; ev = {x['pile'] for x in json.loads((W / 'evaluation_rows.json').read_text())}
lists = dict(held=(held, heldsha), validation=(set(val), set(val.values())), upcoming=(set(up), set(up.values())), reserved=(set(), res), evaluation=(ev, set()))
print(f'view {name[:8]}: held {len(held)}, validation {len(val)}, upcoming {len(up)}, reserved {len(res)} piles, evaluation {len(ev)}')
for arg in [a for a in sys.argv[1:] if a != '--moves']:
    root = Path(arg) if Path(arg).is_absolute() else P / arg; files = sorted(root.glob('trajectories/pile_*/*/trajectory.json')) or sorted(root.glob('**/trajectory.json'))
    if not files: print(f'\n{arg}: NOTHING FOUND'); continue
    docs = [json.loads(f.read_text()) for f in files]; names, sha = {d['pile_id'] for d in docs}, {d['pile_sha256'] for d in docs}
    shared = {k: len({d['pile_id'] for d in docs if d['pile_id'] in n or d['pile_sha256'] in s}) for k, (n, s) in lists.items()}; only = {d['correction'].get('use') for d in docs} == {'evaluation only'}; free = len({d['pile_id'] for d in docs if d['pile_sha256'] not in res and d['pile_id'] not in val})
    good = (free == 0) if only else not any(shared.values())
    print(f"\n{arg}: {'OK' if good else 'PROBLEM'} | {len(docs)} recordings, {len(names)} piles, {'evaluation only' if only else 'training'} | piles shared {shared}" + (f' | outside the reserved piles {free}' if only else '') + f" | {dict(Counter(d['command']['phrase'] for d in docs))} moments {dict(Counter(d['correction'].get('moment') for d in docs))} | not successful {sum(not d['success'] for d in docs)}, excluded {sum(bool(d.get('sft_exclusion')) for d in docs)}, engines {len({d['engine']['native_sha256'] for d in docs})}, same motion twice {len(docs) - len({d['motion_sha256'] for d in docs})}")
    if moves:
        go = []
        for f, d in zip(files, docs):
            t = load_trajectory(f.parent, robots=D / 'robot'); robot = robot_of(t); k = d['correction']['decision_tick']; i = int(np.searchsorted(t.observation_ticks, k)); q = t['joint_positions_rad']; w = np.asarray(t['requested_joint_targets_rad'])
            if i < 6 or k + 250 >= len(w): continue
            still = np.linalg.norm(robot.hand(q[i]) - robot.hand(q[i - 6])) * 1e3 < 1.
            shut = [j for j in np.flatnonzero(t['tick_phase'] == 'close') if j >= k]; near = d['command']['phrase'] == 'grasp' and bool(shut) and np.linalg.norm(robot.hand(q[int(np.abs(t.observation_ticks - shut[0]).argmin())]) - robot.hand(q[i])) * 1e3 < 20
            go.append((d['command']['phrase'] + (' within 20 mm of its grasp' if near else ''), still, np.linalg.norm(robot.hand(w[k + 250]) - robot.hand(w[k])) * 1e3, abs(np.degrees(w[k + 250][5] - w[k][5]))))
        for c in sorted({g[0] for g in go}):
            own = np.array([g[2:] for g in go if g[0] == c and g[1]])
            if len(own): print(f"   {c}, hand standing still: {len(own)} of {sum(g[0] == c for g in go)} | first 0.5 s: hand {np.median(own[:, 0]):.1f} mm, jaw {np.median(own[:, 1]):.1f} deg (medians); under 2 mm AND 2 deg {np.mean((own[:, 0] < 2) & (own[:, 1] < 2)):.0%}")
