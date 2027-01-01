"""Do the weights pull the hand back over the last millimetres, and can they see where it is? One renderer, then one set of weights at a time.

usage: near.py OUT NAME=WEIGHTS...     OUT gets rendered.pkl and NAME.npz. What is there is not done again. Stops at the files rollouts_off and near_stop.
Evaluation piles: near-eval (98 grasps, 4 draws of noise). Training piles, only to fit the regression: near-train (one window per recording). Nothing is trained.
"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

CODE = Path('/Users/matt/lego-robot-play')
sys.path[:0] = [str(CODE / 'src'), str(CODE / 'scripts')]
H, ROOT, DRAWS, MOST = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 4, int(os.environ.get('MOST_TRAIN', 1311))
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
PARTS = os.environ.get('PARTS', 'eval,train').split(',')  # Folders near-PART beside this script; all but train are evaluation sets.


def leave():
    if (H / 'rollouts_off').exists() or (H / 'near_stop').exists():
        raise SystemExit('asked to stop: gives everything back')


def build(out, config, normalization):
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import EVALUATION, CorrectionBatches

    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=normalization, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    kept = {}
    for part, use in ((p, None if p == 'train' else EVALUATION) for p in PARTS):
        batches = CorrectionBatches(H / f'near-{part}/sft', make, seed=0, workers=1, renderer={'samples': 256}, use=use)
        try:
            entries, keys, rows = batches.snapshot.view.report['corrections'], [], []
            for key, (_, command, segment, _, _) in sorted(batches.snapshot.data.items()):
                rid, frame = batches.snapshot.segments[segment][0]['recording_id'], int(key.rsplit(':', 1)[1])
                if frame == entries[rid]['decision_frame']:
                    keys.append(key); rows.append(dict(recording=rid, trajectory=batches.snapshot.view.report['recordings'][rid]['trajectory'], frame=frame, moment=entries[rid].get('moment')))
            keys, rows = keys[:MOST], rows[:MOST]
            samples = []
            for low in range(0, len(keys), 50):
                leave()
                samples += [packet['sample'] for packet in batches.packets(keys[low:low + 50])]
                say(part, len(samples), 'of', len(keys), 'rendered')
            kept[part] = dict(samples=samples, rows=rows)
        finally:
            batches.close()
    (out / 'rendered.tmp').write_bytes(pickle.dumps(kept)); (out / 'rendered.tmp').rename(out / 'rendered.pkl')
    return kept


def main():
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
    from so101.trajectory_data import decode_actions

    out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
    torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
    kept = pickle.loads((out / 'rendered.pkl').read_bytes()) if (out / 'rendered.pkl').exists() else None
    for name, where in (part.split('=') for part in sys.argv[2:]):
        if (out / f'{name}.npz').exists():
            continue
        leave()
        policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.float().eval()
        kept = kept or build(out, config, statistics)
        seen, model, found = {}, policy.model, {}
        hook = model.action_out_proj.register_forward_pre_hook(lambda _, args: seen.__setitem__('action', args[0].detach()))  # The last denoising step stays.
        inner = model.vlm_with_expert.forward

        def forward(*args, **kwargs):
            result = inner(*args, **kwargs)
            inputs = kwargs.get('inputs_embeds')
            if inputs is not None and inputs[1] is None:
                seen['prefix'] = result[0][0].detach()
            return result
        model.vlm_with_expert.forward = forward
        try:
            with isolated_evaluation(policy, 'mps'), torch.no_grad():
                for part in PARTS:
                    samples, plans = kept[part]['samples'], []
                    for draw in range(DRAWS if part != 'train' else 1):
                        rows = []
                        for low in range(0, len(samples), 16):
                            leave()
                            some = samples[low:low + 16]
                            batch = default_collate(some); batch['images'] = batch['images'].float().div_(255)
                            chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[961000 + draw] * len(some), sample_actions=True)
                            last = batch['history_action'].numpy()[:, -1] * statistics['action_std'] + statistics['action_mean']
                            rows.append(decode_actions(chosen.float().cpu().numpy(), last, statistics))
                            if draw == 0:
                                slot = torch.tensor([[r == 'object' for r in s['roles']].index(True) for s in some])
                                prefix, count = seen['prefix'].float().cpu(), config.max_entities
                                found.setdefault(f'{part}_object', []).append(prefix[torch.arange(len(some)), prefix.shape[1] - count + slot].numpy())
                                found.setdefault(f'{part}_prefix', []).append(prefix[:, :-count].mean(1).numpy())
                                found.setdefault(f'{part}_action', []).append(seen['action'][:, :15].float().mean(1).cpu().numpy())
                                found.setdefault(f'{part}_wanted', []).append(decode_actions(batch['actions'].numpy()[..., :6], last, statistics))
                        plans.append(np.concatenate(rows))
                    found[f'{part}_plans'] = np.stack(plans)
                    say(name, part, 'scored')
        finally:
            hook.remove(); del model.vlm_with_expert.forward
        np.savez_compressed(out / f'{name}.tmp.npz', **{k: np.concatenate(v) if isinstance(v, list) else v for k, v in found.items()})
        (out / f'{name}.tmp.npz').rename(out / f'{name}.npz')
        del policy, model, inner
        torch.mps.empty_cache()
    say('NEAR DONE')


if __name__ == '__main__':
    main()
