"""Where do the ~0.10 s of the GPU for one decision of a play go (coordinator, Dec 31 22:0xZ)? And what do larger batches and half precision gain, and how far do they move the plans?
Real states, C-1's weights. The GPU for itself, about 3 minutes. usage: split_decide.py WEIGHTS PKL"""
from collections import defaultdict
import copy
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from loop_play import Playing
from rl_sft import ROOT, load_entity_checkpoint, say


def main():
    loaded = load_entity_checkpoint(ROOT / 'outputs' / sys.argv[1], 'mps')
    loaded[0].float().eval()
    rows = pickle.loads(Path(sys.argv[2]).read_bytes())
    sizes, clock, on = (4, 8, 16, 24, 32), defaultdict(float), [False]
    policy = Playing(loaded, sizes=sizes)
    net = loaded[0].model.vlm_with_expert
    vlm = net.get_vlm_model()

    def timed(name, holder, method):
        """The method with the GPU waited for before and after it; so the parts add up, a little slower than without."""
        old = getattr(holder, method)

        def run(*args, **more):
            if not on[0]:
                return old(*args, **more)
            torch.mps.synchronize()
            began = time.perf_counter()
            try:
                return old(*args, **more)
            finally:
                torch.mps.synchronize()
                own = name(args, more) if callable(name) else name
                clock[own] += time.perf_counter() - began
        setattr(holder, method, run)
    timed('inputs: collate, words, transfer', policy, 'observation')
    timed('image encoder', vlm.vision_model, 'forward')
    timed('connector', vlm.connector, 'forward')
    timed(lambda args, more: 'language model, once' if (more.get('inputs_embeds') or [None, None])[1] is None else 'action steps, ten times', net, 'forward')

    def ask(size, count=6):
        some = lambda k: [dict(rows[(k * size + i) % len(rows)]['sample']) for i in range(size)]
        policy.decide(some(0), list(range(size)))  # Warm.
        torch.mps.synchronize()
        clock.clear()
        began, plans = time.perf_counter(), []
        for k in range(count):
            plans.append(policy.decide(some(k), list(range(size)))[0])
        return (time.perf_counter() - began) / count, np.concatenate(plans)

    say('SECONDS A DECISION by batch size, nothing beside it')
    kept = {}
    for size in sizes:
        spent, kept[size] = ask(size)
        say(f'   {size:2} together: {spent / size:.4f} s each, {spent:.2f} s a batch')
    on[0] = True
    for size in (16, 32):
        spent, _ = ask(size)
        parts = {name: value / 6 / size for name, value in clock.items()}
        say(f'PARTS of a decision in batches of {size}, ms:', {name: round(1e3 * value, 1) for name, value in sorted(parts.items(), key=lambda x: -x[1])}, '| rest', round(1e3 * (spent / size - sum(parts.values())), 1), '| whole', round(1e3 * spent / size, 1))
    on[0] = False
    first = kept[16][:16]
    say('PLANS of the same states in batches of 32 against 16: most apart', float(np.abs(kept[32][:16] - first).max()), '(normalized units)')
    for name, kind in (('float16', torch.float16), ('bfloat16', torch.bfloat16)):
        try:
            with torch.autocast('mps', dtype=kind):
                spent, plans = ask(16)
            say(f'{name} by autocast: {spent / 16:.4f} s each | plans apart from full precision: median {np.median(np.abs(plans[:16] - first)):.5f}, most {np.abs(plans[:16] - first).max():.4f}')
        except Exception as error:
            say(name, 'does not run:', repr(error)[:200])
    another = np.abs(policy.decide([dict(rows[i]['sample']) for i in range(16)], list(range(100, 116)))[0] - first)
    say(f'For comparison, another noise: median {np.median(another):.5f}, most {another.max():.4f}')
    say('SPLIT OVER')


if __name__ == '__main__':
    main()
