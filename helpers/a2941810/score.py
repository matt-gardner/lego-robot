"""Scores weights per window and per state, for ranges over piles and for a look at where they differ. GPU guest: one renderer, then one set of weights at a time.

usage: score.py OUT NAME=WEIGHTS...      WEIGHTS relative to outputs. OUT gets windows.json, states.json and NAME.npz; what is there is not done again.
The same windows, states and noise as in training, but 4 draws of noise. Stops at the file rollouts_off.
"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

CODE = Path('/Users/matt/lego-robot-play')
sys.path[:0] = [str(CODE / 'src'), str(CODE / 'scripts')]
H, ROOT, DRAWS = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), int(os.environ.get('DRAWS', 4))
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def leave():
    if (H / 'rollouts_off').exists():
        raise SystemExit('rollouts_off: gives everything back')


def build(out, config, normalization):
    """Everything rendered once and kept on disk: the validation windows and the same-state set."""
    import numpy as np
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.same_state import SameState
    from so101.sft_view import current
    from so101.trajectory_data import load_trajectory
    from train_rl import Panel

    data = ROOT / 'data'
    root = data / 'sft/revisions' / current(data / 'sft')
    panel = Panel(root, config, normalization, out).panel
    say(len(panel.cache), 'validation windows rendered')
    windows = []
    for member, command in zip(panel.members, panel.commands, strict=True):
        ident = member['id'].split(':')[0]
        t = load_trajectory(data / 'trajectories' / panel.ds.view.report['recordings'][ident]['trajectory'])
        windows.append(dict(id=member['id'], recording=ident, trajectory=str(t.folder.relative_to(data / 'trajectories')), command=command, tick=member['tick'], pieces=len(t.parts), original=member['original']))
    (out / 'windows.json').write_text(json.dumps(windows))
    leave()
    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=normalization, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    states = SameState(data / 'corrections/round-1-evaluation/sft', make, seed=961000, renderer={'samples': 256}, draws=DRAWS)
    say(len(set(states.states)), 'states with', len(states.states), 'targets rendered')
    (out / 'states.json').write_text(json.dumps(dict(states=states.states, moments=states.where, piles=states.piles)))
    kept = dict(cache=panel.cache, commands=panel.commands, samples=states.samples, states=states.states, seeds=states.seeds, limits=[np.asarray(x) for x in states.limits])
    (out / 'rendered.tmp').write_bytes(pickle.dumps(kept))
    (out / 'rendered.tmp').rename(out / 'rendered.pkl')
    return kept


def main():
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
    from so101.trajectory_data import decode_actions

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
    kept = pickle.loads((out / 'rendered.pkl').read_bytes()) if (out / 'rendered.pkl').exists() else None
    for name, where in (part.split('=') for part in sys.argv[2:]):
        if (out / f'{name}.npz').exists():
            continue
        leave()
        policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.float().eval()  # Saved in half precision; training scored in full.
        kept = kept or build(out, config, statistics)
        found, coefficients = {}, (1., 1., .1)
        with isolated_evaluation(policy, 'mps'), torch.no_grad():
            for part, samples, seeds in (('windows', [s for s, _ in kept['cache']], [s for _, s in kept['cache']]), ('states', kept['samples'], kept['seeds'])):
                plans, losses = [], []
                for draw in range(DRAWS):
                    rows = []
                    for low in range(0, len(samples), 16):
                        leave()
                        some, own = samples[low:low + 16], [(s + 1000003 * draw) & 0x7fffffff for s in seeds[low:low + 16]]
                        batch = default_collate(some)
                        if part == 'states':
                            batch['images'] = batch['images'].float().div_(255)
                        args = policy, batch, config, 'mps', 'blind', False, 1., *coefficients
                        chosen = supervised_batch_losses(*args, micro_batch_size=16, window_seeds=own, sample_actions=True)
                        last = batch['history_action'].numpy()[:, -1] * statistics['action_std'] + statistics['action_mean']
                        rows.append(decode_actions(chosen.float().cpu().numpy(), last, statistics))
                        if part == 'windows':
                            losses += [float(row['action_loss']) for row in supervised_batch_losses(*args, micro_batch_size=16, window_seeds=own)]
                        if draw == 0:
                            found.setdefault(f'{part}_wanted', []).append(decode_actions(batch['actions'].numpy()[..., :6], last, statistics))
                    plans.append(np.concatenate(rows))
                found[f'{part}_plans'], found[f'{part}_wanted'] = np.stack(plans), np.concatenate(found[f'{part}_wanted'])
                if losses:
                    found['windows_loss'] = np.reshape(losses, (DRAWS, -1))
        np.savez_compressed(out / f'{name}.tmp.npz', **found)
        (out / f'{name}.tmp.npz').rename(out / f'{name}.npz')
        say(name, 'scored; loss of the first draw', {c: round(float(np.mean([l for l, k in zip(found['windows_loss'][0], kept['commands']) if k == c])), 4) for c in sorted(set(kept['commands']))})
        del policy
        torch.mps.empty_cache()


if __name__ == '__main__':
    main()
