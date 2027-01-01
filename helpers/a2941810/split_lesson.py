"""What do the lessons gain from larger pieces (LESSON_PIECES, now 4, chosen on Dec 29 only for memory)? The same windows, the same noise: seconds, gradients, memory at 4, 8, 16. The GPU for itself, ~3 min.
usage: split_lesson.py SET-OF-NEW-ANSWERS      environment as test_steady.sh sets it"""
import os
from pathlib import Path
import sys
import time

import numpy as np


def main():
    import torch
    from rl_sft import DATA, ROOT, MaskTraining, attach_mask_head, load_entity_checkpoint, number, open_encoder, say, trainer
    from so101.control_model.dense_render_memory import footprint
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    policy, config, normalization = load_entity_checkpoint(ROOT / 'outputs' / os.environ['WEIGHTS'], 'mps')
    policy.float().eval()
    policy.model.box_to_base = .78
    for p in policy.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {key: p for key, p in policy.named_parameters() if p.requires_grad}
    learns.update(open_encoder(policy, number('IMAGE_LAYERS', 4)))
    policy.model.rl_train_full_model = True
    attach_mask_head(policy, torch.load(ROOT / 'outputs' / os.environ['HEAD'], map_location='cpu', weights_only=True))
    MaskTraining(policy, 2e-4, None)
    policy.model.mask_to_base, policy.model.mask_to_images = number('MASK_TO_BASE', .5), number('MASK_TO_IMAGES', .25)
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()

    def make(where):
        found = EntityTrajectoryDataset(where, 50, 4, 4, normalization=normalization, excluded_sources=(), wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.blind_grasps, found.untaught_moments, found.cut_pauses, found.open_table = True, {}, {}, True, .5
        return found
    own = CorrectionBatches(DATA / 'corrections' / sys.argv[1] / 'sft', make, workers=1, renderer={'samples': 256})
    batches = [own.batch(48), own.batch(16)]  # As the corrections and the ordinary windows of a step.
    own.close()

    def lesson(pieces):
        for p in learns.values():
            p.grad = None
        for k, batch in enumerate(batches):
            torch.manual_seed(k)
            torch.mps.manual_seed(k)
            np.random.seed(k)
            trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=pieces, accumulate_gradients=True, loss_scale=.5, depth=(.02, .8, 1., 1.))
        torch.mps.synchronize()
    first = None
    for pieces in (4, 8, 16, 4, 8, 12, 16):
        torch.mps.empty_cache()
        lesson(pieces)
        began, most = time.time(), 0
        for _ in range(3):
            lesson(pieces)
            most = max(most, torch.mps.driver_allocated_memory())
        took = (time.time() - began) / 3
        found = {key: p.grad.detach().clone() for key, p in learns.items() if p.grad is not None}
        first = first or found
        size = float(torch.sqrt(sum((g ** 2).sum() for g in first.values())))
        apart = float(torch.sqrt(sum(((first[key] - found[key]) ** 2).sum() for key in first))) / size
        say(f'pieces of {pieces:2}: {took:.2f} s for 64 windows | gradient apart from pieces of 4: {apart:.2e} of its size | graphics {most / 1e9:.1f} GB, this process {footprint(os.getpid()) / 1e9:.1f} GB')
    say('LESSON SPLIT OVER')


if __name__ == '__main__':
    main()
