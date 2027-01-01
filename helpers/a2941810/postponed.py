"""Does the plan say "close in a moment" for ever? From the stored plans of grasps: while the hand stands within 15 mm of the recorded grasp, when does each plan begin to close, does that time move on from one decision to the next, and does the hand move. usage: postponed.py SET..."""
import json, os, sys
from collections import defaultdict
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
R = Path(os.environ['LEGO_ROOT']) / 'data/trajectories'
SHUT = 6  # Degrees below the opening at the decision from which on a plan closes.
for name in sys.argv[1:]:
    F = Path('validation') / name; per = defaultdict(list); chains = []; attempts = 0
    for r in map(json.loads, open(F / 'attempts.jsonl')):
        if r['command'] != 'grasp': continue
        t = load_trajectory(R / r['trajectory']); robot = robot_of(t); p = t['tick_phase']; close = int(np.flatnonzero(p == 'close')[0]); at = robot.hand(t['joint_positions_rad'][int(np.abs(t.observation_ticks - close).argmin())])
        z = np.load(F / 'decisions' / f"{r['attempt']}.npz"); plans, before = z['plan_rad'], z['applied_before_rad']; widest = np.degrees(before[:, 5]).max(); chain = []; attempts += 1
        for d in range(len(plans)):
            hand = robot.hand(before[d]); jaw = np.degrees(plans[d][:, 5]); now = np.degrees(before[d][5])
            if np.linalg.norm(hand - at) * 1e3 > 15 or now < widest - SHUT: chain.append(None); continue  # Away, or already closing.
            shut = np.flatnonzero(jaw < now - SHUT); chain.append(shut[0] / 30 if len(shut) else np.inf)
            path = np.array([robot.hand(q) for q in plans[d][[0, 15, 30, 49]]]) * 1e3; per['moves in the first 0.5 s, mm'].append(np.linalg.norm(path[1] - path[0])); per['moves in the whole plan, mm'].append(np.linalg.norm(path[3] - path[0]))
        chains.append((r['success'], chain))
    s = np.array([x for _, c in chains for x in c if x is not None]); pairs = np.array([(a, b) for _, c in chains for a, b in zip(c, c[1:]) if a is not None and b is not None and np.isfinite(a) and a >= .5])
    print(f'== {name}: {attempts} grasps, {len(s)} decisions with the hand within 15 mm and the jaw open')
    if not len(s): continue
    print(f'   the plan closes: within 0.5 s {np.mean(s < .5):.0%}, at 0.5-1.0 s {np.mean((s >= .5) & (s < 1)):.0%}, at 1.0-1.7 s {np.mean((s >= 1) & np.isfinite(s)):.0%}, not at all {np.mean(np.isinf(s)):.0%}; median of those that close {np.median(s[np.isfinite(s)]) if np.isfinite(s).any() else float("nan"):.2f} s')
    if len(pairs):
        b = pairs[:, 1]; print(f'   after a plan that closes later than 0.5 s, the next one, 0.5 s on ({len(pairs)} pairs): closes sooner by 0.3-0.7 s as it should {np.mean((pairs[:, 0] - b > .3) & (pairs[:, 0] - b < .7)):.0%}, sooner by less or not at all {np.mean((pairs[:, 0] - b <= .3) & np.isfinite(b)):.0%}, no closing any more {np.mean(np.isinf(b)):.0%}; medians {np.median(pairs[:, 0]):.2f} -> {np.median(b):.2f} s')
    for k, v in per.items(): print(f'   {k}: median {np.median(v):.1f}, under 2 mm {np.mean(np.array(v) < 2):.0%}')
    for ok in (True, False):
        n = [sum(x is not None for x in c) for good, c in chains if good == ok]; w = [sum(x is not None and np.isfinite(x) for x in c) for good, c in chains if good == ok]
        if n: print(f"   {'successes' if ok else 'failures'} {len(n)}: decisions standing there with open jaw, median {np.median(n):.0f}, of them with a closing in the plan {sum(w)}/{sum(n)}")
