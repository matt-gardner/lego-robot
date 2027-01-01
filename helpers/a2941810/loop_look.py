"""Completes a round's row of the continuous loop with what the plays show (first hold, empty closings, wrong piece) and appends it to OUT/plays.jsonl, the learning curve. CPU, in a process of its own, so the lessons go on meanwhile.
usage: loop_look.py PLAYS-FOLDER OUT/plays.jsonl ROW-AS-JSON"""
from collections import defaultdict
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

from standard_result import look


from play_groups import group_of


def main():
    folder, log, row = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
    plays = [line for line in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()) if line['round'] == row['round']]
    commands = defaultdict(lambda: dict(played=0, succeeded=0))
    kind = lambda play: group_of(play)  # As loop_play.kind_of: places far out are counted apart.
    kinds = {play['attempt']: kind(play) for play in plays}
    for play in plays:
        commands[kind(play)]['played'] += 1
        commands[kind(play)]['succeeded'] += bool(play['success'])
    try:
        with Pool(3) as pool:
            seen = pool.map(look, [(str(folder), play) for play in plays if play['command'] in ('grasp', 'place')])
        for command in ('grasp', 'place', 'far', 'piece'):
            own = [s for s in seen if kinds[s['attempt']] == command]
            if own:
                first = [30. if s['first_hold_s'] is None else s['first_hold_s'] for s in own]
                commands[command].update(ever_held=sum(s['first_hold_s'] is not None for s in own), first_hold_s_median=round(float(np.median(first)), 1), held_at_first_try=sum(s['first_hold_s'] is not None and not any(x['at'] < s['first_hold_s'] for x in s['shuts']) for s in own),
                                         empty_closings_a_play=round(float(np.mean([s['empty'] for s in own])), 2), wrong_piece_carried=int(sum(s['wrong_carried_s'] > .5 for s in own)))
    except Exception as error:  # The success counts stand in any case.
        row['look_failed'] = repr(error)[:200]
    try:  # The wrist at the first closing against the planner's own grasp, where the start's recording has one of this piece (retold tasks have none): over 30 degrees askew, half-turn twins counted as equal.
        from wrist_side import look as wrist
        with Pool(3) as pool:
            turns = pool.map(wrist, [(str(folder), play) for play in plays if play['command'] in ('grasp', 'place')])
        for command in ('grasp', 'place', 'far', 'piece'):
            known = [t['off'] for t in turns if kinds[t['attempt']] == command and 'off' in t]
            if known:
                commands[command].update(wrist_known=len(known), wrist_over_30_askew=sum(o > 30 for o in known), wrist_off_deg_median=round(float(np.median(known)), 0))
    except Exception as error:
        row['wrist_failed'] = repr(error)[:200]
    try:  # Pieces pushed away before the first closing (coordinator, Jan 1): way_in.py.
        import way_in
        with Pool(3) as pool:
            ways = pool.map(way_in.look, [(str(folder / 'plays') if (folder / 'plays/motion').exists() else str(folder), play) for play in plays if play['command'] in ('grasp', 'place')])
        row['way_in'] = way_in.row(ways)
        clean = {json.loads(line)['task'].removesuffix('_rest') for line in (folder.parent / 'tasks/also-in-lessons.jsonl').read_text().splitlines() if line.strip()} if (folder.parent / 'tasks/also-in-lessons.jsonl').exists() else set()
        apart = [play for play in plays if play['start'].removesuffix('_rest') in clean]
        row['pieces_also_in_lessons'] = [sum(bool(play['success']) for play in apart), len(apart)]
    except Exception as error:
        row['way_in_failed'] = repr(error)[:200]
    row.update(commands=dict(commands), share_40_or_more_pieces=round(float(np.mean([play['pieces'] >= 40 for play in plays])), 2) if plays else None, share_80_or_more=round(float(np.mean([play['pieces'] >= 80 for play in plays])), 2) if plays else None)
    with log.open('a') as file:
        file.write(json.dumps(row) + '\n')
    print('CURVE', json.dumps(row))


if __name__ == '__main__':
    main()
