"""Closes too early, measured fairly (coordinator, Dec 31): the planner's standing still is no longer taught, so a plan that closes on arrival is right. A state counts as "not yet" only if the planner, with its pauses cut out (pauses.kept), closes a second or more later; and a closing there is a fault if the hand is then over 3 mm or 5 degrees of roll away from where the planner closes.
usage: too_early.py count | WEIGHTS-BELOW-OUTPUTS ...      count: CPU only. The states are those of rl_mix.py's panel, piles never taught."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MIX_POOL', 'mix-live-3')
os.environ.setdefault('TURNS_SET', 'turns-live-3')
import numpy as np

import rl_mix as m
from pauses import kept
from push_panel import hand
from so101.trajectory_data import encode_joints


def main():
    import hashlib
    import torch
    mix = m.Mix(json.loads((m.ROOT / 'outputs/night-3/weights-3280-mean/metadata.json').read_text())['normalization'], 1)
    rows, s = mix.asked['single'], mix.statistics
    first = np.array([r['first'] for r in rows])
    cut = []
    for r in rows:
        wanted = np.asarray(r['wanted'], float)
        stay = kept(encode_joints(wanted, r['limits']), shut=wanted[:, 5] < -.1)
        shut = np.flatnonzero(wanted[stay, 5] < r['applied'][5] - .1)
        cut.append(-1 if r['applied'][5] < -.1 else int(shut[0]) if len(shut) else 99)
    cut = np.array(cut)
    before, after = first >= 30, (first >= 30) & (cut >= 30)
    print('states', len(rows), '| planner closes 1 s or more later: as recorded', before.sum(), ', pauses cut', after.sum(), '| now within 0.5 s', ((first >= 30) & (cut >= 0) & (cut < 15)).sum(), '| never in the plan', (first >= 99).sum())
    if sys.argv[1] == 'count':
        return
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    for name in sys.argv[1:]:
        loaded = load_entity_checkpoint(m.ROOT / 'outputs' / name, 'mps')
        loaded[0].float().eval()
        kept_plans = {}
        measure = mix.measure

        class Keep:
            robot = measure.robot

            def __call__(self, plans, last):
                kept_plans.setdefault('plans', []).append(np.asarray(plans))
                return measure(plans, last)
        mix.measure = Keep()
        with torch.no_grad():
            seen = mix.panel(BatchPolicy(loaded, sizes=(16,)).decide)
        mix.measure = measure
        tally = dict(recorded=[], cut=[], fault=[], far=[])
        for plans in kept_plans['plans'][:2]:
            own = measure(plans, [r['applied'] for r in rows])[0]
            for i, r in enumerate(rows):
                soon = 0 <= own[i] < 15
                if before[i]:
                    tally['recorded'].append(soon)
                    if first[i] < 99:
                        there, here = np.asarray(r['wanted'], float)[first[i]], plans[i][max(own[i], 0)] if soon else None
                        far = soon and (1e3 * np.linalg.norm(hand(here) - hand(there)) > 3 or abs(np.degrees(here[4] - there[4])) > 5)
                        if soon:
                            tally['far'].append((round(float(1e3 * np.linalg.norm(hand(here) - hand(there))), 1), round(float(abs(np.degrees(here[4] - there[4]))), 1)))
                        tally['fault'].append(bool(far))
                    else:
                        tally['fault'].append(bool(soon))
                if after[i]:
                    tally['cut'].append(soon)
        print(name, 'panel says', seen['closes_too_early'], '|', {k: f'{np.mean(v):.1%} of {len(v)}' for k, v in tally.items() if k != 'far'}, '| mm and degrees from the planner\'s closing', sorted(tally['far']))
        del loaded
        torch.mps.empty_cache()


if __name__ == '__main__':
    main()
