"""The very tasks of one round of the loop once more with other weights, same seeds, to tell harder tasks from worse weights (coordinator, Dec 31 22:1xZ). Goes to a folder of its own: never taught, not on the curve.
usage: replay_round.py SERVER ROUND OUT      environment as loop_c.sh: WEIGHTS, RECORDINGS, ENGINE_SHA256"""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main():
    import loop_play
    from loop_play import L, Plays, kind_of
    from rl_sft import ROOT, load_entity_checkpoint, say
    server, out = ROOT / 'data/collection-logs/episode-tests' / sys.argv[1], Path(sys.argv[3])
    first = [line for line in map(json.loads, (L / 'plays/attempts.jsonl').read_text().splitlines()) if line['round'] == int(sys.argv[2])]
    wanted = {line['start']: line for line in first}
    rows = [row for file in sorted((L / 'tasks').glob('*.json')) for row in json.loads(file.read_text()) if row['name'] in wanted]
    assert len(rows) == len(wanted) and not (out / 'plays').exists()
    (out / 'tasks').mkdir(parents=True)
    (out / 'tasks/again.json').write_text(json.dumps(rows))
    os.environ.update(LOOP_TASKS=','.join(f'{kind}={count}' for kind, count in Counter(map(kind_of, rows)).items()), LOOP_LEAST='1', KEEP_STATES='0')
    loaded = load_entity_checkpoint(ROOT / 'outputs' / os.environ['WEIGHTS'], 'mps')
    loaded[0].float().eval()
    plays = Plays(loaded, {}, {}, out, server, os.environ['ENGINE_SHA256'], say, folder=out)
    plays.name = os.environ['WEIGHTS']
    until = time.time() + 300
    while time.time() < until and sum(map(len, plays.ready().values())) < len(rows):
        time.sleep(1)
        plays.tend()
    say('ready', {kind: len(own) for kind, own in plays.ready().items()}, 'of', len(rows))
    plays.play(0)
    again = {line['start']: line for line in map(json.loads, (out / 'plays/attempts.jsonl').read_text().splitlines())}
    for kind in ('place', 'far', 'grasp', 'push'):
        both = [name for name in again if kind_of(wanted[name]) == kind]
        a, b = [wanted[name]['success'] for name in both], [again[name]['success'] for name in both]
        say(f'{kind}: the loop {sum(a)} of {len(both)}, {os.environ["WEIGHTS"]} {sum(b)} | only the loop {sum(x and not y for x, y in zip(a, b))}, only these weights {sum(y and not x for x, y in zip(a, b))}')
    plays.looking.wait(120)
    say('REPLAY OVER')


if __name__ == '__main__':
    main()
