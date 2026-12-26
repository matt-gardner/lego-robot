"""Score saved weights on the validation set in degrees, whatever statistics they were trained with.

usage: score_actions.py DATA WEIGHTS... [--draws 1] [--output FILE]

WEIGHTS are folders with model.pt and metadata.json, such as a run's training/best.
Actions are sampled from the policy as it would run them and compared with the recorded
ones: mean absolute error over the 50-step chunk and over its first 15 steps. Nothing is simulated.
Three guesses that need no policy are scored first; weights are only useful if they beat them.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('weights', type=Path, nargs='+')
    parser.add_argument('--draws', type=int, default=1, help='Noise draws per window; the first is the one training uses')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')
    os.environ.setdefault('SO101_LDRAW_SOURCE', str((args.data / 'catalog/source').resolve()))
    import torch
    from torch.utils.data import default_collate

    from so101.control_model.dense_validation import DenseValidationPanel, action_error, baseline_errors
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.sft_view import SftView, current

    root = args.data.absolute() / 'sft/revisions' / current(args.data / 'sft')
    training, results, panel = tuple(SftView(root).report['train_segments']), [], None
    for folder in args.weights:
        policy, config, statistics = load_entity_checkpoint(folder, 'mps')
        policy.eval()
        if panel is None:
            provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
            exact = provider.seen = Errors() if config.seen_command else None  # Told without errors, as training scores it.
            dataset = EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=statistics, excluded_sources=training,
                                              wrist_rgb_provider=provider, current_rgb_only=True, box_sights=config.box_sights, seen_command=exact)
            panel, told = DenseValidationPanel(dataset, provider, folder / 'unused', 961000 + 100000, root), config.seen_command
            panel.build()
            batch = default_collate([sample for sample, _ in panel.cache])
            for name, errors in baseline_errors(batch, statistics).items():
                results.append(dict(baseline=name, all=action_error(errors, panel.commands)))
                print(json.dumps(results[-1]), flush=True)
            built = {k: np.asarray(v) for k, v in statistics.items()}
        elif any(not np.allclose(built[k], v) for k, v in statistics.items()):
            raise SystemExit(f'{folder} uses other statistics; score it in a separate call')
        elif told != config.seen_command:
            raise SystemExit(f'{folder} is told of its piece in another way; score it in a separate call')
        begin, draws = time.monotonic(), []
        with torch.no_grad():
            for draw in range(args.draws):
                sampled, recorded = panel.sampled_actions(policy, config, 'mps', 'blind', (1., 1., .1), draw)
                draws.append(np.abs(sampled - recorded))
        original = [i for i, member in enumerate(panel.members) if member['original']]
        results.append(dict(weights=str(folder), seconds_per_draw=(time.monotonic() - begin) / args.draws, windows=len(panel.members),
                            each_draw=[action_error(errors, panel.commands)['arm_degrees'] for errors in draws],
                            all=action_error(np.mean(draws, 0), panel.commands),
                            original=action_error(np.mean(draws, 0)[original], [panel.commands[i] for i in original])))
        print(json.dumps(results[-1]), flush=True)
        del policy
    if args.output:
        args.output.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()
