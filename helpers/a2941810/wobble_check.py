"""Wobble (difference from a 75 ms Gaussian) at the full 500 Hz and at 30 Hz, commanded and actual: the 12 replayed failures (noise 0.1) and their recordings."""
import json, numpy as np
from pathlib import Path
from so101.exchange import load
from so101.rollout_policy import Episode, command_wobble
from so101.trajectory_data import load_trajectory
import os; D = Path(os.environ['LEGO_ROOT']); E = D/'data/collection-logs/episode-tests'; found = json.loads(Path(__file__).with_name('all_fail_outcomes.json').read_text())
def full(x, dt=.002, s=.075):
    x = np.degrees(np.asarray(x)[:, :5]); r = np.arange(-150, 151); w = np.exp(-.5 * (r * dt / s) ** 2); n = np.convolve(np.ones(len(x)), w, 'same')
    return ((x - np.stack([np.convolve(c, w, 'same') for c in x.T], 1) / n[:, None]) ** 2)
def at30(x, ticks):
    e = Episode('e', 's', 0); e.decisions = [dict(time_s=0., rows=len(ticks), targets=np.asarray(x)[ticks])]; return e
A = {k: [] for k in ('policy commanded', 'policy actual', 'recording commanded', 'recording actual')}; B = {'policy commanded': [], 'recording commanded': []}
for row in json.loads((E/'all-fail-samples.json').read_text()):
    t = load_trajectory(D/'data/trajectories'/row['recording']); at = found[row['name'] + '-0']['late_start']['tick']
    for who, m in [('recording', t), *(('policy', load(E/f"rl-show-1/motion/{row['name']}-{s}.npz")[1]) for s in (0, 1))]:
        u, q = m['requested_joint_targets_rad'][at:], m['tick_joint_positions_rad'][at:]; A[who + ' commanded'].append(full(u)); A[who + ' actual'].append(full(q)); B[who + ' commanded'].append(at30(u, np.round(np.arange(0, len(u) - 17, 1000 / 60)).astype(int)))
for k, v in A.items(): print(f'{k:22} full rate {np.sqrt(np.concatenate(v).mean(0)).mean():.3f} deg' + (f', at 30 a second {command_wobble(B[k]):.3f}' if k in B else ''))
