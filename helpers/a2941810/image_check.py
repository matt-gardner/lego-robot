"""Open image parts with the real weights on the CPU: gradient, saved and read back, memory of what the backward pass keeps, time. usage: image_check.py LAYERS..."""
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

sys.path[:0] = ['/Users/matt/lego-robot-image/src']
import torch
from dataclasses import replace
from torch.utils.data import default_collate

from so101.control_model import modeling_entity_smolvla as m
from so101.control_model.image_parts import ImageTraining, open_image_parts
from so101.train_entity_sim import supervised_batch_losses

W, ROOT, N = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 4
torch.set_num_threads(4)
corrections = pickle.loads((W / 'turned/panel.pkl').read_bytes()).samples[:N]
ordinary = [s for s, _ in pickle.loads((W / 'score/rendered.pkl').read_bytes())['cache'][:N]]
K = ROOT / 'outputs/entity-sft-corrections-2-same-model/training'


def losses_of(policy, config, samples):
    batch = default_collate(samples)
    batch['images'] = batch['images'].float()
    if batch['images'].max() > 1.5:
        batch['images'] = batch['images'] / 255
    torch.manual_seed(5)
    return supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=N)[0]


def plan(policy, config):
    batch = default_collate(corrections)
    batch['images'] = batch['images'].float().div_(255)
    with torch.no_grad():
        return supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=N, window_seeds=[7] * N, sample_actions=True)


base = None
for layers in (None, *map(int, sys.argv[1:])):
    policy, config, statistics = m.load_entity_checkpoint(K, 'cpu')
    policy.train()
    policy.model.box_to_base = .78
    policy.model.vlm_with_expert.lm_expert.float()
    if layers is not None:
        open_image_parts(policy.model, layers)
        config = replace(config, image_layers=layers)
        images = ImageTraining(policy, layers, 1e-5)
        print(f'--- connector and {layers} layers: {sum(p.numel() for p in images.own.values()) / 1e6:.1f} million numbers')
    else:
        print('--- frozen, as now')
    first = plan(policy, config)
    base = first if base is None else base
    print('  plan against the frozen model, largest difference in the usual spreads', f'{float((first - base).abs().max()):.4f}')
    kept = {}

    def pack(x):
        kept[x.untyped_storage()._cdata] = x.untyped_storage().nbytes()
        return x
    began = time.time()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        loss = losses_of(policy, config, corrections)['loss']
    weights = sum(p.untyped_storage().nbytes() for p in policy.parameters() if p.untyped_storage()._cdata in kept)
    loss.backward()
    print(f'  kept for the backward pass {(sum(kept.values()) - weights) / 1e9 / N:.3f} GB per window; forward and backward {time.time() - began:.0f} s for {N}')
    if layers is None:
        continue
    size = lambda part: float(sum((p.grad.double() ** 2).sum() for n, p in images.own.items() if part in n and p.grad is not None) ** .5)
    missing = [n for n, p in images.own.items() if p.grad is None or not p.grad.abs().max() > 0]
    print('  corrections: gradient in the connector', f'{size("connector"):.3g}', 'in the encoder', f'{size("vision_model"):.3g}', '| arrays without any', missing)
    policy.zero_grad(set_to_none=True)
    losses_of(policy, config, ordinary)['loss'].backward()
    print('  ordinary windows: connector', f'{size("connector"):.3g}', 'encoder', f'{size("vision_model"):.3g}')
    before = {n: p.detach().clone() for n, p in images.own.items()}
    images.step()
    moved = max(float((p - before[n]).abs().max()) for n, p in images.own.items())
    print('  one step at 1e-5 moves a number by at most', f'{moved:.2e}', '; arrays that moved', sum(not torch.equal(p, before[n]) for n, p in images.own.items()), 'of', len(before))
    policy.eval()
    now = plan(policy, config)
    with tempfile.TemporaryDirectory() as folder:
        m.save_entity_checkpoint(Path(folder), policy, config, __import__('json').loads((K / 'metadata.json').read_text())['source_checkpoint'], statistics, exist_ok=True)
        again, read, _ = m.load_entity_checkpoint(Path(folder), 'cpu')
        again.eval()
        own = dict(again.named_parameters())
        print('  read back: settings', read.image_layers, '| image parts equal to the bit', all(torch.equal(own[n], p) for n, p in images.own.items()), '| plan equal to the bit', torch.equal(plan(again, read), now), '| changed plan', f'{float((now - first).abs().max()):.4f}', flush=True)
        try:
            sys.modules.pop('unused', None)
            m.EntityModelConfig(**{**__import__('json').loads((Path(folder) / 'entity_config.json').read_text()), 'unknown': 1})
        except TypeError:
            print('  code without this setting refuses the checkpoint')
