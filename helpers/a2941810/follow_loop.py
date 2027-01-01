"""The simulator's "Newest" follows the running loop (Matt, Jan 1: "make it so the simulator is always running the latest model"). Every save of the loop (state.pt, every 40 steps) holds the running mean; here it becomes a folder of weights the play worker can load,
and play-chosen.json names it. CPU only, low priority; neither the loop nor the worker is touched or started anew. The worker looks at play-chosen.json when a try begins and keeps those weights to its end.
A save that is broken, missing or not finite changes nothing: the one before stays. The last two folders are kept, and any a try of the last half hour began with.
usage: nice -n 15 follow_loop.py OUT TEMPLATE-WEIGHTS [once]      ends when the file follow-stop lies beside this script"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import torch

W, O = Path(__file__).resolve().parent, Path(os.environ['LEGO_ROOT']) / 'outputs'
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def chosen(weights, text):
    part = W / 'play-chosen.part'
    part.write_text(json.dumps(dict(weights=weights, note=text)))
    part.replace(W / 'play-chosen.json')


def make(state_file, template, live):
    began, saved = time.time(), state_file.stat().st_mtime
    state = torch.load(state_file, map_location='cpu', weights_only=False, mmap=True)  # The loop puts a new file in place of this one; what is open here stays whole.
    whole = dict(torch.load(O / template / 'model.pt', map_location='cpu', weights_only=True, mmap=True))
    for key, value in state['mean'].items():
        name = key if key in whole else f'model.{key}'
        if name not in whole or whole[name].shape != value.shape:
            raise ValueError(f'{key}: not in the template')
        if not torch.isfinite(value).all():
            raise ValueError(f'{key}: not finite')
        whole[name] = value.to(whole[name].dtype).clone()
    name = f"step-{state['step']}-mean"
    folder, part = live / name, live / f'.{name}.part'
    if folder.exists():
        return folder, state['step'], saved, 0.
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    torch.save(whole, part / 'model.pt')
    torch.save({key: value.clone() for key, value in state['masks']['model'].items()}, part / 'mask_head.pt')
    shutil.copy(O / template / 'entity_config.json', part / 'entity_config.json')
    shutil.copy(O / template / 'metadata.json', part / 'metadata.json')  # Last, as the worker expects it.
    again = torch.load(part / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    if again.keys() != whole.keys():
        raise ValueError('written incompletely')
    part.rename(folder)
    return folder, state['step'], saved, time.time() - began


def main(out, template, once=''):
    state_file, live, done, failed = O / out / 'state.pt', O / f'{out}-live', None, None
    while not (W / 'follow-stop').exists():
        try:
            at = state_file.stat().st_mtime
            if at not in (done, failed):
                try:
                    folder, step, saved, took = make(state_file, template, live)
                except Exception as problem:  # The one before stays.
                    failed = at
                    say('SAVE NOT TAKEN', repr(problem)[:300])
                    continue
                chosen(str(folder.relative_to(O)), f"loop, step {step}, {time.strftime('%H:%M', time.localtime(saved))}")
                done = at
                say('NEWEST', folder.name, f'made in {took:.1f} s, {time.time() - saved:.0f} s after the save')
                try:
                    tries = {x['weights'] for x in list(json.loads((W / 'play-tries.json').read_text()).values())[-3:] if isinstance(x, dict)}
                except (OSError, ValueError, KeyError):
                    tries = set()
                old = sorted(live.glob('step-*-mean'), key=lambda f: f.stat().st_ctime)[:-2]
                for f in old:
                    if str(f.relative_to(O)) not in tries or time.time() - f.stat().st_ctime > 5400:
                        shutil.rmtree(f)
        except OSError as problem:
            say(repr(problem)[:200])
        if once:
            return
        time.sleep(10)
    say('FOLLOWING OVER')


if __name__ == '__main__':
    main(*sys.argv[1:])
