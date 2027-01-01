"""At which layer of the frozen language model does the lie go? The action part reads keys and values of every layer, not only the end. usage: lie_layers.py (GPU for a minute, one set of weights)"""
import hashlib
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks
from torch.utils.data import default_collate

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import supervised_batch_losses

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
torch.mps.set_per_process_memory_fraction(10e9 / torch.mps.recommended_max_memory())
about, out = np.load(W / 'read-lie/about.npz'), W / 'read-lie/layers.npy'
if not out.exists():
    samples = [r['sample'] for r in pickle.loads((W / 'panels/plans-grasp-turned-piece-20261226.pkl').read_bytes())]
    assert len(samples) == len(about['turn'])
    policy, config, _ = load_entity_checkpoint(ROOT / 'outputs/entity-sft-corrections-2-same-model/training', 'mps')
    policy.float().eval()
    found = []
    with torch.no_grad():
        for low in range(0, len(samples), 16):
            batch = default_collate(samples[low:low + 16])
            batch['images'] = batch['images'].to('mps').float() / 255
            o = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=2, inputs_only=True)
            prefix, pad, attention, _ = policy.model._prefix_with_entities(*o)
            _, cache = policy.model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
            found.append(torch.stack([layer.values[:, :, -4].flatten(1) for layer in cache.layers], 1).float().cpu().numpy())
    np.save(out, np.concatenate(found))
    del policy
x = torch.tensor(np.load(out))
torch.set_num_threads(4)
turn, piles, joints = torch.tensor(about['turn']).float(), about['pile'], torch.tensor(about['joints'].astype(np.float32))
held = np.array([int(hashlib.sha256(str(p).encode()).hexdigest(), 16) % 5 == 0 for p in piles])
train, test = np.flatnonzero(~held), np.flatnonzero(held)
want = torch.stack([torch.cos(2 * turn), torch.sin(2 * turn)], 1)
print('values of the told piece\'s token, layers', x.shape[1], 'x', x.shape[2])
said = []
for layer in range(x.shape[1]):
    f = torch.cat(((x[:, layer] - x[train, layer].mean(0)) / (x[train, layer].std(0) + 1e-6), (joints - joints[train].mean(0)) / joints[train].std(0)), 1)
    torch.manual_seed(0)
    net, pick = torch.nn.Sequential(torch.nn.Linear(f.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 2)), np.random.default_rng(0)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
    for step in range(1500):
        i = pick.choice(train, 64)
        loss = (net(f[i]) - want[i]).square().sum(1).mean()
        opt.zero_grad(), loss.backward(), opt.step()
    with torch.no_grad():
        a = np.arctan2(*net(f[test]).numpy().T[::-1])
    said.append(f'{np.median(np.degrees(np.abs(np.angle(np.exp(1j * (a - 2 * turn[test].numpy()))))) / 2):.0f}')
print('median error of the needed turn on unseen piles by layer (guessing 26):', ' '.join(said))
