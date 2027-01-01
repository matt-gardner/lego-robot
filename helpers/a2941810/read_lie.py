"""Can the lie of the piece be read from what the picture parts give today? A small reader on the picture's tokens predicts the turn the planner needs (mod 180 degrees), on piles it never saw.
usage: read_lie.py features NAME=WEIGHTS...   |   read_lie.py read NAME...        Diagnosis only: nothing of the policy is trained."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch
from torch import nn

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
SETS = [Path('/Users/matt/data/dockyard/lego-planner-takeover/corrections') / name for name in os.environ.get('SETS', 'grasp-turned-piece-20261226').split()]
OUT = W / 'read-lie'
OUT.mkdir(exist_ok=True)
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def rows():
    from so101.trajectory_data import load_trajectory
    found = []
    for folder in SETS:
        for r in pickle.loads((W / f'panels/plans-{folder.name}.pkl').read_bytes()):
            t = load_trajectory(folder / 'trajectories' / r['pile'] / r['id'])
            told, phase, tick = np.asarray(t['requested_joint_targets_rad']), np.asarray(t['tick_phase']), t.doc['correction']['decision_tick']
            close = [i for i in np.flatnonzero(phase == 'close') if i >= tick]
            if close:
                found.append(dict(r, turn=float(told[close[0], 4] - told[max(tick - 1, 0), 4])))
    return found


if sys.argv[1] == 'features':
    from torch.utils.data import default_collate
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import supervised_batch_losses
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
    data = rows()
    say(len(data), 'pictures of', len({r['pile'] for r in data}), 'piles; turn needed, degrees, 5/50/95 of 100:', np.percentile(np.degrees(np.abs([r['turn'] for r in data])), (5, 50, 95)).round())
    places = [r['sample']['roles'].index('object') for r in data]
    np.savez(OUT / 'about.npz', turn=[r['turn'] for r in data], pile=[r['pile'] for r in data], box=np.array([np.r_[np.asarray(r['sample']['entity_box'])[p], np.asarray(r['sample']['entity_camera_position'])[p]] for r, p in zip(data, places)]), joints=np.array([np.asarray(r['sample']['history_state'])[-1] for r in data]))
    for name, where in (a.split('=') for a in sys.argv[2:]):
        policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.float().eval()
        kept = {'before': [], 'after': []}
        connector = policy.model.vlm_with_expert.get_vlm_model().connector
        hook = connector.register_forward_hook(lambda m, i, o: (kept['before'].append(i[0].detach().half().cpu().numpy()), kept['after'].append(o.detach().half().cpu().numpy())) and None)
        with torch.no_grad():
            for low in range(0, len(data), 16):
                if (W / 'rollouts_off').exists():
                    raise SystemExit('asked to stop')
                batch = default_collate([r['sample'] for r in data[low:low + 16]])
                batch['images'] = batch['images'].to('mps').float() / 255
                observation = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=2, inputs_only=True)
                prefix, pad, attention, _ = policy.model._prefix_with_entities(*observation)
                (features, _), _ = policy.model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
                kept.setdefault('read', []).append((features * pad[..., None]).half().cpu().numpy())  # What the language model makes of it, all tokens.
        hook.remove()
        for key, value in kept.items():
            np.save(OUT / f'{name}-{key}.npy', np.concatenate(value))
            say(name, key, np.concatenate(value).shape)
        del policy
        torch.mps.empty_cache()
    raise SystemExit


class Reader(nn.Module):
    """The box of the piece asks, the picture's tokens answer; two layers."""
    def __init__(self, tokens, width, box, size=128):
        super().__init__()
        self.take, self.place = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size)), nn.Parameter(torch.randn(tokens, size) * .02)
        self.ask = nn.Sequential(nn.Linear(box, size), nn.GELU(), nn.Linear(size, size))
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(size, 4, 256, .2, batch_first=True, norm_first=True) for _ in range(2))
        self.out = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 2))

    def forward(self, tokens, box):
        q, memory = self.ask(box)[:, None], self.take(tokens) + self.place
        for layer in self.layers:
            q = layer(q, memory)
        return self.out(q[:, 0])


about = np.load(OUT / 'about.npz')
turn, piles = torch.tensor(about['turn']).float(), about['pile']
want = torch.stack([torch.cos(2 * turn), torch.sin(2 * turn)], 1)
box = torch.tensor(np.c_[about['box'], about['joints']]).float()
box = (box - box.mean(0)) / box.std(0).clamp_min(1e-4)
held = np.array([int(hashlib.sha256(str(p).encode()).hexdigest(), 16) % 5 == 0 for p in piles])
train, test = np.flatnonzero(~held), np.flatnonzero(held)
error = lambda out, i: np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(*out.detach().cpu().numpy().T[::-1]) - 2 * turn[i].numpy()))))) / 2
say(len(train), 'pictures to learn from,', len(test), 'on', len(set(piles[test])), 'unseen piles; always the same answer:', f'{np.median(error(want[train].mean(0, keepdim=True).expand(len(test), 2), test)):.0f} deg median')
DEV = os.environ.get('DEVICE', 'mps')
for name in sys.argv[2:]:
    x = torch.tensor(np.zeros((len(turn), 1, 8), np.float16) if name == 'box-only' else np.load(OUT / f'{name}.npy'))
    x = x.float().reshape(len(x), -1, x.shape[-1]).to(DEV)
    for share in (.25, 1.):
        results = []
        for seed in range(2):
            torch.manual_seed(seed)
            names = np.array(sorted(set(piles[train])))
            use = set(np.random.default_rng(seed).permutation(names)[:int(share * len(names))])
            own = np.array([i for i in train if piles[i] in use])
            net = Reader(x.shape[1], x.shape[2], box.shape[1]).to(DEV)
            steps = 1500
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps)
            pick = np.random.default_rng(seed)
            for _ in range(steps):
                i = pick.choice(own, 64)
                loss = (net(x[i], box[i].to(DEV)) - want[i].to(DEV)).square().sum(1).mean()
                opt.zero_grad(), loss.backward(), opt.step(), plan.step()
            net.eval()
            with torch.no_grad():
                results.append((error(net(x[test], box[test].to(DEV)), test), error(net(x[own], box[own].to(DEV)), own)))
        e, own_e = np.concatenate([r[0] for r in results]), np.concatenate([r[1] for r in results])
        say(f'{name:16} {share:.0%} of the piles ({len(own)} pictures): unseen piles median {np.median(e):5.1f} deg, within 15 deg {(e < 15).mean():.0%} (guessing 17%) | learned ones {np.median(own_e):.1f} deg')
