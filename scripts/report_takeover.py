"""What planner_takeover.py found, in numbers: can each decision still be saved, how far apart are the plans, and when do attempts go wrong?

usage: report_takeover.py RUN [--json OUT.json]

Decisions of one attempt are not independent, so everything is also counted by attempt. ``aim`` is the distance from where the
policy was heading (its hand when it means to close the jaws, or at the end of its plan) to the nearest grasp that worked.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

SHUT = -.1  # Radians, as in so101.grasp_continuation, which needs the robot libraries.
STAGES = 'before contact', 'in contact', 'holding', 'after a miss'


def first_close(attempt):
    """Seconds from the start of the policy's part until its jaws begin to close all the way for the first time, or None."""
    with np.load(attempt['attempt']['motion'], allow_pickle=False) as file:
        jaw = file['requested_joint_targets_rad'][attempt['decisions'][0]['tick']:, 5]
    shut = np.flatnonzero(jaw < SHUT)
    if not len(shut):
        return None
    before = jaw[max(0, shut[0] - 500):shut[0] + 1]  # Closing takes less than a second.
    return .002 * float(max(0, shut[0] - 500) + np.flatnonzero(before >= before.max() - .02)[-1])


def middle(values):
    values = [v for v in values if v is not None]
    return f'{np.median(values):5.1f} ({np.percentile(values, 25):.1f}-{np.percentile(values, 75):.1f})' if values else '    -'


def story(attempt):
    """One attempt in a few facts. Times are seconds into the policy's part."""
    rows, close = attempt['decisions'], first_close(attempt)
    touched = next((r['time_s'] for r in rows if r['stage'] != 'before contact'), None)
    lost = next((r['time_s'] for i, r in enumerate(rows) if not any(later['success'] for later in rows[i:])), None)
    before = [r for r in rows if close is None or r['time_s'] <= close]
    return dict(name=rows[0]['name'], succeeded=bool(attempt['attempt'].get('success')), start_kind=attempt['attempt'].get('start_kind'), label=attempt['attempt'].get('label'),
                decisions=len(rows), saved=sum(r['success'] for r in rows), first_close_s=close, first_touch_s=touched, lost_for_good_s=lost,
                first_not_saved_s=next((r['time_s'] for r in rows if not r['success']), None), last=before[-1] if before else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    attempts = [json.loads(path.read_text()) for path in sorted(args.run.glob('*.json'))]
    stories = [story(attempt) for attempt in attempts]
    for succeeded in (False, True):
        chosen = [(a, s) for a, s in zip(attempts, stories) if s['succeeded'] == succeeded]
        if not chosen:
            continue
        rows = [r for a, _ in chosen for r in a['decisions']]
        print(f"\n{'SUCCESSFUL' if succeeded else 'FAILED'} ATTEMPTS: {len(chosen)}, with {len(rows)} decisions; {sum(r['success'] for r in rows)} can be saved, {sum(r['tries'][0]['success'] for r in rows)} at the first try")
        for stage in STAGES:
            here = [r for r in rows if r['stage'] == stage]
            good = [r for r in here if r['success']]
            names = len({r['name'] for r in here})
            print(f"  {stage:15s} {len(good):4d}/{len(here):<4d} in {names:3d} attempts; first try {sum(r['tries'][0]['success'] for r in here):4d}; {dict(Counter(r['kind'] for r in good))}")
            print(f"      apart after 0.5 s {middle([r['mm_half_second'] for r in good])} mm, {middle([r['deg_half_second'] for r in good])} deg; after 1.6 s {middle([r['mm_end'] for r in good])} mm, {middle([r['deg_end'] for r in good])} deg; aim {middle([r.get('aim_mm') for r in good])} mm, {middle([r.get('aim_deg') for r in good])} deg")
        told = [s for _, s in chosen]
        print('  every decision saved in', sum(s['saved'] == s['decisions'] for s in told), 'attempts; lost for good at the end in', sum(s['lost_for_good_s'] is not None for s in told))
        print('  first touches a piece at', middle([s['first_touch_s'] for s in told]), 's; jaws first close at', middle([s['first_close_s'] for s in told]), 's; never close:', sum(s['first_close_s'] is None for s in told))
        last = [s['last'] for s in told if s['last'] and s['first_close_s'] is not None]
        print('  last decision before the jaws close: can be saved', sum(r['success'] for r in last), 'of', len(last), '; stage', dict(Counter(r['stage'] for r in last)),
              '; aim', middle([r.get('aim_mm') for r in last if r['success']]), 'mm', middle([r.get('aim_deg') for r in last if r['success']]), 'deg')
        split = defaultdict(list)
        for s in told:
            split[s['start_kind'], s['label']].append(s)
        for key, group in sorted(split.items(), key=str):
            print('   ', key, len(group), 'attempts, decisions saved', f"{sum(s['saved'] for s in group)}/{sum(s['decisions'] for s in group)}")
    print('\nwhy tries failed:', Counter((t['kind'], t['why']) for a in attempts for r in a['decisions'] for t in r['tries'] if not t['success']).most_common())
    if args.json:
        args.json.write_text(json.dumps(stories, indent=1))


if __name__ == '__main__':
    sys.exit(main())
