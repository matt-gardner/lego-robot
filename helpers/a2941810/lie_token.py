"""Where does the lie get lost? The turn the planner needs, read from ONE token at each stage: box numbers, the token made of them, the same token after the frozen language model. CPU. usage: lie_token.py"""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
torch.set_num_threads(4)
about = np.load(W / 'read-lie/about.npz')
turn, piles, box, joints = torch.tensor(about['turn']).float(), about['pile'], about['box'].astype(np.float32), about['joints'].astype(np.float32)
state = torch.load(ROOT / 'outputs/entity-sft-corrections-2-same-model/training/model.pt', map_location='cpu', mmap=True, weights_only=True)
part = lambda name: state[f'model.{name}'].float()
numbers = torch.zeros(len(box), 15)
numbers[:, :9], numbers[:, 12:] = torch.tensor(box[:, :9]), torch.tensor(box[:, 9:12])
numbers[:, 9] = 1.
hidden = torch.nn.functional.silu(numbers @ part('entity_numeric_proj.0.weight').T + part('entity_numeric_proj.0.bias'))
token = hidden @ part('entity_numeric_proj.2.weight').T + part('entity_numeric_proj.2.bias')
read = np.load(W / 'read-lie/s670-read.npy', mmap_mode='r')
after = torch.tensor(np.asarray(read[:, -4], np.float32))  # The told piece stands first of the four places.
lost = torch.tensor(np.asarray(read[:, -3:], np.float32)).abs().max()
print('the three unused places are zero:', float(lost) == 0)
held = np.array([int(hashlib.sha256(str(p).encode()).hexdigest(), 16) % 5 == 0 for p in piles])
train, test = np.flatnonzero(~held), np.flatnonzero(held)
want = torch.stack([torch.cos(2 * turn), torch.sin(2 * turn)], 1)
error = lambda out, i: np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(*out.numpy().T[::-1]) - 2 * turn[i].numpy()))))) / 2
scene = {}
shape = np.r_[2:5, 6:9]
for name, x in (('joints alone', torch.zeros(len(box), 1)), ('box numbers', torch.tensor(box)), ('place only, no outline', torch.tensor(np.delete(box, shape, 1))), ('token before', token), ('token after the language model', after)):
    # As the action part sees it: divided by ONE number for all, so small differences stay small. And with each number brought to the same spread.
    for how in ('as it is', 'each number to the same spread'):
        f = (x - x[train].mean(0)) / (x[train].std(0) + 1e-6 if how != 'as it is' else x[train].std(0).square().mean().sqrt() + 1e-9)
        f = torch.cat((f, torch.tensor((joints - joints[train].mean(0)) / joints[train].std(0))), 1)
        torch.manual_seed(0)
        net, pick = torch.nn.Sequential(torch.nn.Linear(f.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 2)), np.random.default_rng(0)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
        said = []
        for step in range(1, 3001):
            i = pick.choice(train, 64)
            loss = (net(f[i]) - want[i]).square().sum(1).mean()
            opt.zero_grad(), loss.backward(), opt.step()
            if step in (200, 1000, 3000):
                with torch.no_grad():
                    said.append(f'{np.median(error(net(f[test]), test)):.1f}')
        print(f'{name:32} {how:32} median error on unseen piles after 200 / 1,000 / 3,000 steps: {" / ".join(said)} deg', flush=True)
