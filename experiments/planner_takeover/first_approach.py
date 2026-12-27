"""Does the policy dare to close? The share of attempts whose plan shuts the jaws when the hand first gets near the grasp. usage: first_approach.py HANDS.json [LIST.json]

HANDS.json comes from compare_runs.py. For each run:
near      the first decision after the hand-over, before any closing, at which the hand is at most 15 mm beside the nearest fitting grasp and at most 15 mm above it (lower counts too); the turn does not matter. The piece lies where it lies then.
closes    the plan made at this decision, 50 rows at 30 Hz (1.67 s), has a row whose jaw order is below grasping.SHUT = -0.1 rad. Whether the row is reached before the next plan does not matter.
Attempts that never get near are counted apart and are not in the share.
LIST.json gets {run: {attempt: decision}}: to ask another model the same question on the same input (decisions/<attempt>.npz, row <decision>) without playing.
"""
import json
from pathlib import Path
import sys

import numpy as np

BESIDE, ABOVE = 15., 15.


def near(row):
    """Number of the decision, or None."""
    return next((k for k, look in enumerate(row['plans']) if look['hand'] and look['hand']['level'] <= BESIDE and look['hand']['high'] <= ABOVE), None)


def main():
    rows, listed = json.loads(Path(sys.argv[1]).read_text()), {}
    for run in sorted({row['run'] for row in rows}):
        some = [(row, near(row)) for row in rows if row['run'] == run]
        looks = [row['plans'][k] for row, k in some if k is not None]
        shuts = [look['shuts'] is not None for look in looks]
        listed[run] = {row['attempt']: k for row, k in some if k is not None and 'attempt' in row}
        middle = lambda key: np.median([look['hand'][key] for look in looks]).round(1)
        print(f"{run}: near {len(looks)} of {len(some)}, closes {sum(shuts)} = {np.mean(shuts):.0%} (+- {np.sqrt(np.mean(shuts) * (1 - np.mean(shuts)) / len(shuts)):.0%}); medians: after {np.median([look['s'] for look in looks]):.1f} s, beside {middle('level')} mm, high {middle('high')} mm, turn {middle('turn')} degrees; "
              f"closes at all {sum(row['closings'] > 0 for row, _ in some)}, successes {sum(row['success'] for row, _ in some)}")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(listed, indent=0))


if __name__ == '__main__':
    main()
