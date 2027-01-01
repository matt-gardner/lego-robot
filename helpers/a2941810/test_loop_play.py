"""First round of loop_play.py with fixed weights, in the loop's own folder: its failures go to the planners like those of the loop. Checks that the weights in memory are the same before and after. Needs the GPU alone and a training server.
usage: test_loop_play.py SERVER [prepare]      environment WEIGHTS, RECORDINGS, ENGINE_SHA256, LOOP_TASKS. prepare: only has the server make the starts ready; CPU, may run beside a training."""
import json
import os
from pathlib import Path
import sys
import time

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main():
    import torch
    from loop_play import L, Plays
    from rl_sft import ROOT, load_entity_checkpoint, say
    out, server, only = Path('/tmp/loop-play-test'), ROOT / 'data/collection-logs/episode-tests' / sys.argv[1], 'prepare' in sys.argv
    out.mkdir(exist_ok=True)
    loaded = (None, None, None) if only else load_entity_checkpoint(ROOT / 'outputs' / os.environ['WEIGHTS'], 'mps')
    learns = {}
    if not only:
        loaded[0].float().eval()
        learns = dict(sorted((key, p) for key, p in loaded[0].named_parameters() if p.is_floating_point())[::10])
    mean = {key: p.detach().clone() for key, p in learns.items()}
    before = [float(p.detach().float().sum()) for p in learns.values()]
    plays = Plays(loaded, learns, mean, out, server, os.environ['ENGINE_SHA256'], say)
    plays.name = os.environ['WEIGHTS']
    until = time.time() + 300
    while time.time() < until and sum(map(len, plays.ready().values())) < sum(plays.many.values()):
        time.sleep(2)
        plays.tend()
    say('ready', {command: len(own) for command, own in plays.ready().items()}, 'tasks known', len(plays.rows), 'refused tasks', dict(plays.refused), 'refused by the server', [v for v in plays.asked.values() if v.startswith('refused')][:3])
    if only:
        return
    row = plays.play(0)
    say('weights as before', before == [float(p.detach().float().sum()) for p in learns.values()], 'graphics GB', round(torch.mps.driver_allocated_memory() / 1e9, 1))
    lines = [line for line in map(json.loads, (L / 'plays/attempts.jsonl').read_text().splitlines()) if line['round'] == plays.round]
    say(len(lines), 'lines, files there', all((L / 'plays' / kind / f"{line['attempt']}.npz").exists() for line in lines for kind in ('motion', 'decisions')), 'fields', sorted(lines[0]))
    plays.looking.wait(120)
    say('left on the server', len(plays.asked), row['success'])


if __name__ == '__main__':
    main()
