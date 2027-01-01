"""Scores weights by the measures of round four's stop lines, from pictures rendered before: ordinary error, spread of the turn, push parting. One program, nothing rendered.
usage: score4.py OUT.json NAME=WEIGHTS...   Ends itself above 11 GB, below 30% free memory, at +500 MB swap, or at the file rollouts_off. Finished weights stay in OUT.json."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import threading
import time

sys.path[:0] = [__import__('os').environ['CHECKOUTS'] + '/lego-robot-next/src']
import numpy as np
import psutil
import torch
from torch.utils.data import default_collate

from so101.control_model.dense_render_memory import footprint
from so101.control_model.dense_validation import action_error
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions

W, ROOT, B, WEIGHTS = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 8, (1., 1., .1)
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
peak, swap = 0., psutil.swap_memory().used


free = [0., 100]


def agreed_free():
    """Free memory in percent as ``memory_pressure`` says it, the figure agreed with the Gallery; asked every two seconds."""
    if time.time() - free[0] > 2:
        free[:] = time.time(), int(subprocess.run(['memory_pressure'], capture_output=True, text=True).stdout.rsplit(':', 1)[1].strip(' %\n'))
    return free[1]


def watch():
    global peak
    while True:
        used = footprint(os.getpid()) / 1e9
        peak = max(peak, used)
        memory, grown = agreed_free(), (psutil.swap_memory().used - swap) / 1e6
        why = 'above 11 GB' if used > 11 else f'only {memory}% free' if memory < 30 else 'swap +500 MB' if grown > 500 else 'asked to stop' if (W / 'rollouts_off').exists() else None
        if why:
            say('STOP:', why, f'{used:.1f} GB')
            os._exit(3)
        time.sleep(.25)


threading.Thread(target=watch, daemon=True).start()
torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
kept = pickle.loads((W / 'score/rendered.pkl').read_bytes())
if os.environ.get('ONLY_LIE'):  # Same arm, history and noise, only the piece's lie differs: does the turn follow it? 21f1f7ff's evaluation set, rendered before.
    lie, out = pickle.loads((W / 'panels/validation.pkl').read_bytes()), Path(sys.argv[1])
    found = json.loads(out.read_text()) if out.exists() else {}
    for name, where in (part.split('=') for part in sys.argv[2:]):
        if name not in found:
            policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
            policy.eval()
            with torch.no_grad():
                found[name] = lie.evaluate(policy, config, 'mps', 'blind', WEIGHTS, st, batch=B)['turned']
            out.write_text(json.dumps(found))
            say(name, json.dumps(found[name])[:700], f'peak {peak:.1f} GB')
            del policy
            torch.mps.empty_cache()
    raise SystemExit
panels = {name: pickle.loads((W / f'panels/{file}.pkl').read_bytes()) for name, file in (('steady', 'steady'), ('far', 'goal-far'), ('near', 'goal-near'))}
say(f'opened, {peak:.1f} GB')
out = Path(sys.argv[1])
found = json.loads(out.read_text()) if out.exists() else {}
SEEDS, first = int(os.environ.get('SEEDS', 4)), {name: list(panel.seeds) for name, panel in panels.items()}
policy = None
for name, where, again in ((*part.split('='), again) for part in sys.argv[2:] for again in range(SEEDS)):  # All seeds of one set of weights after each other.
    base, name = name, f'{name}/{again}'
    if name in found:
        continue
    if policy is None or policy[0] != base:
        policy = held = None
        torch.mps.empty_cache()
        policy = base, *load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy[1].eval()
    held, (_, policy, config, st) = policy, policy
    shift = lambda seed: (int(seed) + 15485863 * again) & 0x7fffffff  # Seed 0 is the training run's own noise.
    for key, panel in panels.items():
        panel.seeds = [shift(seed) for seed in first[key]]
    sampled, recorded = [], []
    with isolated_evaluation(policy, 'mps'), torch.no_grad():
        for low in range(0, len(kept['cache']), B):
            samples, seeds = zip(*kept['cache'][low:low + B])
            batch, seeds = default_collate(list(samples)), [shift(seed) for seed in seeds]
            chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., *WEIGHTS, micro_batch_size=B, window_seeds=seeds, sample_actions=True)
            last = batch['history_action'].numpy()[:, -1] * st['action_std'] + st['action_mean']
            sampled.append(decode_actions(chosen.float().cpu().numpy(), last, st))
            recorded.append(decode_actions(batch['actions'].numpy()[..., :6], last, st))
    sampled, recorded = np.concatenate(sampled), np.concatenate(recorded)
    error = action_error(np.abs(sampled - recorded), kept['commands'], sampled)
    result = dict(degrees=round(error['arm_degrees'], 3), by_command={k: round(v['arm_degrees'], 2) for k, v in error['by_command'].items()})
    for key, panel in panels.items():
        torch.mps.empty_cache()
        scores = panel.evaluate(policy, config, 'mps', 'blind', WEIGHTS, st, batch=B)
        result[key] = scores['steady']['spread_deg'] if key == 'steady' else scores['separation']
    result['windows'] = np.abs(sampled - recorded)[..., :5].mean((1, 2)).round(3).tolist()  # In the order of score/windows.json.
    found[name] = result
    out.write_text(json.dumps(found))
    say(name, json.dumps({k: v for k, v in result.items() if k != 'windows'}), f'peak {peak:.1f} GB')
    policy = held
    torch.mps.empty_cache()
