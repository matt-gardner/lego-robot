"""From which frame on is the roll of a recording taught? The grasps' own table is given; added here for the continuous loop (Dec 31 20:3xZ, Matt's 180 degrees of wrist; agreed with the coordinator):
1. places too teach no roll before the piece is in view (place_seen.py); 2. no roll while over 90 degrees are left and the same grasp the other way round is within reach (roll_side.py)."""
import json
from pathlib import Path

W, INSIDE = Path(__file__).parent, 3  # place_seen.MARGINS[3] = 0 px: what fitted the measured frames of the corrections best.


def add(blind, corrections, say=print):
    """``blind``: {recording id: first frame with the roll}, changed in place."""
    before, places, turns = len(blind), 0, 0
    for name, seen in (('sft-audited-20261226', 'ordinary'), (corrections, 'corrections')):
        made = json.loads((W / f'place-seen-{seen}.json').read_text())
        for rid, row in made.items():
            if row['blind']:
                blind[rid], places = max(blind.get(rid, 0), row['seen']), places + 1
        for rid, row in json.loads((W / f'roll-side-{name}.json').read_text()).items():
            if row.get('first') and row['reachable'] and blind.get(rid, 0) < row['first']:
                blind[rid], turns = row['first'], turns + 1
    say('NO EARLY ROLL: recordings', before, '->', len(blind), '| places that turn before they see', places, '| moved on to 90 degrees left', turns, flush=True)
    return blind


def of_new(rid, folder, command, start, own):
    """The same for one new answer; ``own``: its row of the grasps' table or None. Returns the row to write, or None."""
    from place_seen import one as look
    from roll_side import one as sides
    first = (own['closes'] if own['seen'] is None else own['seen']) if own and own['blind'] else 0
    if command == 'place':
        found = look((rid, folder, start))[1]
        if found and 'error' in found:
            raise RuntimeError(f"{rid}: {found['error']}")
        if found:
            seen = found['first'][INSIDE]
            seen = found['closes'] if seen is None else seen
            if abs(found['roll'][min(seen, len(found['roll']) - 1)] - found['roll'][found['start']]) >= 15.:
                first = max(first, seen)
    turn = sides((rid, folder))[1]
    tries = (json.loads((Path(folder) / 'trajectory.json').read_text()).get('correction') or {}).get('tries')
    last = tries[-1] if isinstance(tries, list) and tries and isinstance(tries[-1], dict) else {}
    blocked = (last.get('twin') or {}).get('short_side_blocked')  # The planner showed that the short side does not go (05e6eddd, Dec 31 20:20Z): then the long turn is the right answer and is taught.
    if blocked and 'not among the nearest' in str(blocked):  # Not found among the 12 nearest grasps; not shown to be blocked (05e6eddd).
        blocked = None
    if turn.get('first') and turn['reachable'] and not blocked:
        first = max(first, turn['first'])
    return dict(own or {}, blind=True, seen=int(first)) if first else own
