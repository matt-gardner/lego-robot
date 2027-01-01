"""A start that none of its tries solved goes to the planners as a play of the continuous loop (262ce8a1, Jan 1: Matt's "all failed go to the planner"): same files and line as loop_play.keep writes, so that the answer becomes a lesson like any other.
One or two tries a start, those that touched the piece longest, since the tries share start and mistakes. Each start once. In rl_sft.py with LOOP_LESSONS=1; usage by hand: rl_failed.py RUN-FOLDER/attempts ENGINE-SHA256 TEST-FOLDER"""
import json
import os
from pathlib import Path
import shutil
import sys
import time


def hand_over(attempts, names, engine, step, folder):
    """``names``: the tries of one start that all failed. Returns the name of the play handed over, or None if that start went before or no try has its files."""
    attempts, folder = Path(attempts), Path(folder)
    lines = {line['attempt']: line for line in map(json.loads, (attempts / 'attempts.jsonl').read_text().splitlines())}
    own = sorted((lines[n] for n in names if n in lines and lines[n]['success'] is False and lines[n]['motion'] and (attempts / 'motion' / f'{n}.npz').exists()), key=lambda row: ((attempts / 'states' / f"{row['attempt']}.states").exists(), (row['outcome'].get('progress') or {}).get('touched_target_ticks', 0), row['decisions']), reverse=True)
    listed = folder / 'attempts.jsonl'
    before = {row['start'] for row in map(json.loads, listed.read_text().splitlines())} if listed.exists() else set()
    if not own or len(own) < len([n for n in names if n in lines and lines[n]['success'] is not None]) or own[0]['start'] in before:
        return None
    if any(line['added_noise'] is None or line.get('use', 'training') != 'training' for line in own):
        raise ValueError('not a start for training')
    for line in own[:2]:  # Two, as agreed with 21f1f7ff (Jan 1 17:1xZ).
        for part in ('decisions', 'motion'):
            (folder / part).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(attempts / part / f"{line['attempt']}.npz", folder / part / f"{line['attempt']}.npz")
        states = attempts / 'states' / f"{line['attempt']}.states"
        if states.exists():  # The planners begin from them instead of replaying; form of loop_steady.py.
            (folder / 'states').mkdir(exist_ok=True)
            shutil.copyfile(states, folder / 'states' / states.name)
            line = dict(line, states=f'states/{states.name}')
        line = dict(line, number=0, repeat=0, for_score=False, engine_sha256=engine, round=-1 - step, step=step, played_at=int(time.time()), from_rl=str(attempts.parent.name), tries_failed=len(own))  # Rounds below 0: no round of the loop, so its curves leave them out.
        with listed.open('a') as file:
            file.write(json.dumps(line) + '\n')
    return [line['attempt'] for line in own[:2]]


if __name__ == '__main__':
    attempts, engine, folder = sys.argv[1:]
    assert Path(folder).resolve() != (Path(os.environ['LEGO_PLANNER']) / 'loop/plays').resolve(), 'by hand only into a folder for trying'
    for row in map(json.loads, (Path(attempts).parent / 'all-failed.jsonl').read_text().splitlines()):
        print(row['name'], hand_over(attempts, row['attempts'], engine, row['update'], folder))
