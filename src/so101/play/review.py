"""What happened in an attempt that the play page kept: how long until the hand holds the piece, what it closed on, where it lost time.

Works on the kept motion alone (joints and poses at 30 frames a second); no physics engine runs. Lengths in millimetres, times in seconds from the
command on. A piece is held while it travels with the hand off the table; jaws that shut fully without that closed on nothing.
"""
import numpy as np

FPS = 30
SHUT, OPENED = -5., 3.  # Degrees of the jaw: below this it met at most a thin wall, and by so much more it is open again.
STEP, RIDES, KEEPS, RAISED = 5, 2.5, 8., 6.  # Frames over which a ride with the hand is judged; mm that the hand must move in them, that a held piece may shift in the hand, and that it must rise.
CLOSE_BY = 90.  # Mm from the grasp site to the middle of a piece that the jaws may hold.
NEAR, AT_GOAL = 40., 10.  # Beside the piece's middle: the hand works on it. From the goal: counts as there.
TOO_HIGH, BESIDE = 18., 8.  # Of the grasp site from the piece's middle when the jaws close on nothing. Hands that hold stand 9 mm above it in the median, nine in ten of them lower than 18.
LATE, LONG = 12., 3.  # Seconds: a first hold later than this leaves little time for a place; standing longer than this is a stop.


def turn(quats):
    """Rotation matrices of ``wxyz`` rows."""
    w, x, y, z = np.moveaxis(np.asarray(quats, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def holds(site, bodies, jaw):
    """``(begin, end, piece)`` of every time that a piece rode in the hand, until the jaws open. Of several, one lying on the other, only the one nearest to the grasp site is told."""
    seen = np.einsum('fji,fkj->fki', turn(site[:, 3:]), bodies[..., :3] - site[:, None, :3])  # The pieces' places in the hand.
    step = np.linalg.norm(site[STEP:, :3] - site[:-STEP, :3], axis=1)
    rides = (step > RIDES)[:, None] & (np.linalg.norm(seen[STEP:] - seen[:-STEP], axis=2) < .25 * step[:, None]) & (np.linalg.norm(seen[:-STEP], axis=2) < CLOSE_BY)
    found = []
    for piece in np.flatnonzero(rides.sum(0) >= STEP):
        begin = 0
        while begin < len(rides) - 3:
            if not rides[begin:begin + 3, piece].all():
                begin += 1
                continue
            away = np.flatnonzero((np.linalg.norm(seen[begin:, piece] - seen[begin, piece], axis=1) > KEEPS) | (jaw[begin:] > jaw[begin] + OPENED))
            end = begin + (int(away[0]) if len(away) else len(seen) - begin)
            if bodies[begin:end, piece, 2].max() - bodies[0, piece, 2] > RAISED:
                found.append((begin, end, int(piece), float(np.linalg.norm(seen[begin, piece]))))
            begin = max(end, begin + 1)
    nearest = [row for row in found if not any(other[3] < row[3] and other[0] < row[1] and row[0] < other[1] for other in found)]
    return [row[:3] for row in sorted(nearest)]


def closings(jaw, taken):
    """``(shut, open again)`` frames of the jaws' full closings while nothing was held."""
    found, begun = [], None
    for i, angle in enumerate(jaw):
        if begun is None:
            if angle < SHUT and i and jaw[:i].max() > SHUT + OPENED:
                begun, low = i, angle
        else:
            low = min(low, angle)
            if angle > max(low, SHUT) + OPENED:
                found.append((begun, i))
                begun = None
    found += [(begun, len(jaw))] if begun is not None else []
    return [row for row in found if not any(begin < row[1] and row[0] < end for begin, end, _ in taken)]


def standing(site, jaw):
    """``(seconds, begin)`` of the longest time in which the hand neither moves 2 mm nor its jaw 2 degrees."""
    best, start = (0, 0), 0
    for i in range(1, len(jaw)):
        while np.linalg.norm(site[i, :3] - site[start, :3]) > 2 or abs(jaw[i] - jaw[start]) > 2:
            start += 1
        best = max(best, (i - start, start))
    return best[0] / FPS, best[1]


def review(site, jaw, bodies, command, target, goal, success, names, seen=()):
    """The facts of one attempt and the kinds of fault in it.

    ``site``: rows ``xyz wxyz`` of the grasp site in metres, ``jaw`` in radians, ``bodies`` the poses of all pieces, one row a frame from the command on.
    ``seen``: ``(time, whether the model marked its piece)`` of each picture.
    """
    site, bodies, jaw = np.array(site, float), np.array(bodies, float), np.degrees(jaw)
    site[:, :3] *= 1e3
    bodies[..., :3] *= 1e3
    at, piece = lambda i: round(i / FPS, 1), bodies[:, target, :3]
    aside, above = np.linalg.norm(site[:, :2] - piece[:, :2], axis=1), site[:, 2] - piece[:, 2]
    arrived = next((i for i in range(len(jaw)) if aside[i] < NEAR and above[i] < 80), None)
    taken = holds(site, bodies, jaw)
    mine, wrong = [row for row in taken if row[2] == target], [row for row in taken if row[2] != target and row[1] - row[0] > FPS // 3]
    first = mine[0][0] if mine else None
    empty = [dict(at=at(begin), until=at(end), beside_mm=round(float(aside[begin])), above_mm=round(float(above[begin]))) for begin, end in closings(jaw, taken) if aside[begin] < 2 * NEAR]
    shifts = np.linalg.norm(bodies[-1, :, :3] - bodies[0, :, :3], axis=1)
    shifts[[target, *(row[2] for row in wrong)]] = 0  # What it carried off is told apart.
    others = [i for i in np.argsort(-shifts) if shifts[i] > 20]
    stands, since = standing(site, jaw)
    facts = dict(success=bool(success), seconds=at(len(jaw) - 1), arrived_s=None if arrived is None else at(arrived), first_hold_s=None if first is None else at(first), empty_closings=empty,
                 other_pieces_held=[dict(at=at(begin), until=at(end), piece=names[which]) for begin, end, which in wrong], stands_s=round(stands, 1), stands_from=at(since),
                 others_moved=len(others), most_moved=[(names[i], round(float(shifts[i]))) for i in others[:3]], nearest_mm=round(float(aside.min())))
    faults = []
    if arrived is None:
        faults.append(dict(kind='never comes to the piece', at=at(int(np.argmin(aside))), note=f'{facts["nearest_mm"]} mm away at best'))
    for row in empty:
        if first is None or row['at'] < at(first):
            high, beside = row['above_mm'] > TOO_HIGH, row['beside_mm'] > BESIDE
            kind = 'closes too high' if high and row['above_mm'] >= row['beside_mm'] else 'closes beside the piece' if beside else 'closes on it and loses it'
            faults.append(dict(kind=kind, at=row['at'], note=f'{row["beside_mm"]} mm beside, {row["above_mm"]} mm above'))
    for row in facts['other_pieces_held']:
        faults.append(dict(kind='takes another piece', at=row['at'], note=f'{row["piece"]}, for {row["until"] - row["at"]:.1f} s'))
    if first is not None and at(first) > LATE and command in ('place', 'grasp'):
        faults.append(dict(kind='holds it late', at=at(first), note=f'at the piece since {facts["arrived_s"]} s'))
    if stands > LONG and first is None and arrived is not None and since >= arrived:
        faults.append(dict(kind='stands still at the piece', at=at(since), note=f'{stands:.1f} s'))
    if goal is not None:
        off = np.linalg.norm(piece[:, :2] - np.asarray(goal[:2], float) * 1e3, axis=1)
        facts.update(goal_mm=round(float(off[-1]), 1), best_goal_mm=round(float(off.min()), 1))
        if command == 'place' and mine:
            facts.update(_ending(piece, off, mine, success, faults, at))
    if seen and (late := [mark for t, mark in seen if arrived is not None and t > at(arrived)]):
        facts['marked'] = round(sum(late) / len(late), 2)
        if facts['marked'] < .6 and not success:
            faults.append(dict(kind='does not see its piece any more', at=next(t for t, mark in seen if t > at(arrived) and not mark), note=f'marked in {round(100 * facts["marked"])} % of its pictures'))
    if not success and command in ('place', 'grasp') and first is None and not any(row['at'] is not None for row in faults):
        faults.append(dict(kind='never closes at the piece', at=at(int(np.argmin(aside + np.abs(above)))), note=f'nearest {round(float(aside.min()))} mm beside'))
    if len(others) > 5 or len(others) and shifts[others[0]] > 60:
        faults.append(dict(kind='pushes the pile about', at=None, note=f'{len(others)} pieces over 20 mm, most {round(float(shifts[others[0]]))} mm'))
    return dict(facts, faults=faults)


def _ending(piece, off, mine, success, faults, at):
    """From the first hold on: when the piece came to its goal, was down there, and was let go."""
    first, last, count = mine[0][0], mine[-1][1], len(off)
    there = next((i for i in range(first, count) if off[i] < AT_GOAL), None)
    low = piece[mine[0][0]:, 2].max() - 15
    down = None if there is None else next((i for i in range(there, count) if piece[i, 2] < low and np.ptp(piece[i:i + 6, 2]) < 1), None)
    kept = last >= count  # In the hand to the end.
    if there is None and not success:
        faults.append(dict(kind='time runs out while carrying' if kept else 'drops it on the way', at=at(first if kept else last), note=f'{off[-1]:.0f} mm from the goal'))
    elif down is not None and (kept or last - down > 2 * FPS):
        faults.append(dict(kind='does not let go', at=at(down), note='until the end' if kept else f'{(last - down) / FPS:.1f} s'))
    elif kept and not success:
        faults.append(dict(kind='time runs out while carrying', at=at(there), note='above the goal'))
    elif not kept and not success and off[-1] >= AT_GOAL:
        faults.append(dict(kind='puts it down beside the goal', at=at(last), note=f'{off[-1]:.0f} mm'))
    return dict(at_goal_s=None if there is None else at(there), down_s=None if down is None else at(down))


LESSONS = {  # What to teach against each kind: at the moment itself, and as the same case in other piles.
    'never comes to the piece': 'the way to the piece from this start and from other robot positions',
    'closes beside the piece': 'the same hand positions beside a piece: shift and turn to the nearest good grasp, then close',
    'never closes at the piece': 'from where the hand goes about near the piece: shift and turn to the nearest good grasp, then close',
    'closes too high': 'hand right above the piece but too high: open, straight down, close',
    'closes on it and loses it': 'grasps of pieces of this shape and lie: deeper, or from another side',
    'takes another piece': 'another piece in the jaws: open at once, straight out, to the told piece',
    'holds it late': 'nothing of its own: the misses before the hold cost the time',
    'stands still at the piece': 'the standing hand: what the planner does from there, without waiting',
    'time runs out while carrying': 'nothing of its own if it held the piece late',
    'drops it on the way': 'firmer grasps of this shape; pick it up again where it fell',
    'does not let go': 'piece at the goal, jaws shut: open at once and leave',
    'puts it down beside the goal': 'piece in the hand a little off the goal: correct, then put it down',
    'does not see its piece any more': 'piece hidden by the hand or another piece: back up until it is seen',
    'pushes the pile about': 'ways to the grasp that keep clear of tall neighbours'}
