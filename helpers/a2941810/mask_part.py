"""The mask loss back in the fast trainer (off since clean-corrections): the head that is there, the loss that is there, on newly rendered windows that kept the told piece's pixels (fresh_render.py: x['masks']['target_mask']).
What the head reads of the picture is stored (patches and tokens of the frozen encoder), so a step costs one more pass of the action part. The head learns alone first; how well it then finds the piece on piles never taught says whether the features know it.
Then its gradient goes into the action part, at most SHARE of what everything else sends there, measured in the run itself."""
from collections import Counter
import time

import numpy as np
import torch
from torch.utils.data import default_collate

import push_scenes
import side_windows
from so101.control_model.mask_head import MaskTraining, attach_mask_head, mask_losses, mask_target

SHARE, RATE, LEAST, MARKED, COVERED = .25, 5e-4, 30, 8, .65  # Share of the gradient; the head's rate as in clean-corrections; pixels (320 x 240) of a piece in view; predicted pixels (128 x 96) below which it marks nothing; a piece that fills less of its box is partly covered.
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def keep_picture(policy):
    """What the head reads, taken where the encoder's answers are made. Returns a function: ``take() -> (patches [n, 768, 768], tokens [n, 64, 960])`` of the last pictures, half precision; the black rows above the picture are left out."""
    seen = {}
    connector = policy.model.vlm_with_expert.get_vlm_model().connector
    hook = connector.register_forward_hook(lambda module, args, output: seen.update(patches=args[0], tokens=output))
    return lambda: (seen['patches'][:, 256:].half().cpu(), seen['tokens'].half().cpu()), hook


def looked_at(x):
    """The told piece's pixels, how many, and how much of its own box they fill."""
    mask = np.unpackbits(x['masks']['target_mask'])[:320 * 240].reshape(240, 320).astype(bool)
    y, c = np.nonzero(mask)
    return mask, len(y), len(y) / max(1, (np.ptp(y) + 1) * (np.ptp(c) + 1)) if len(y) else 0.


class MaskPart:
    def __init__(self, policy, config, device, trainer, windows, not_taught, taught_piles, weights, colour, seed):
        """``windows``: all that carry pixels, with ``patches`` and ``tokens``. ``not_taught``: ids of those from sources whose held-back piles teach nothing; ``taught_piles``: piles that other parts teach."""
        self.policy, self.config, self.device, self.trainer, self.colour, self.rng = policy, config, device, trainer, colour, np.random.default_rng(seed)
        for x in windows:
            x['mask'], x['pixels'], x['fill'] = looked_at(x)
        held, big = [x for x in windows if push_scenes.held(x['pile'])], lambda x: side_windows.pieces(x['pile']) >= 40
        self.pool = [x for x in windows if not push_scenes.held(x['pile'])]
        self.rates = np.array([(.15 if x['pixels'] < LEAST else 1. if x['fill'] < COVERED else .4) * (1. if big(x) else .5) for x in self.pool])
        self.rates /= self.rates.sum()
        clean = [x for x in held if big(x) and x['pixels'] >= LEAST and id(x) in not_taught and x['pile'] not in taught_piles]
        known = [x for x in held if big(x) and x['pixels'] >= LEAST and not (id(x) in not_taught and x['pile'] not in taught_piles)]  # The mask is never taught on them, but the plan is (corrections of own attempts).
        self.asked, of_pile = [], Counter()
        for own, most in ((clean, 96), (known, 48)):
            count = 0
            for i in np.random.default_rng(12).permutation(len(own)):
                if of_pile[own[i]['pile']] < 3 and count < most:
                    of_pile[own[i]['pile']] += 1
                    count += 1
                    self.asked.append(dict(own[i], clean=own is clean))
        attach_mask_head(policy, weights)
        self.training = MaskTraining(policy, RATE)
        self.head = self.training.head
        self.detach()
        self.base, self.to_base, self.ratios, self.taken = [p for p in policy.parameters() if p.requires_grad], 0., [], 0
        say('mask: windows to learn from', len(self.pool), 'on', len({x['pile'] for x in self.pool}), 'piles, partly covered', sum(x['pixels'] >= LEAST and x['fill'] < COVERED for x in self.pool), 'out of view', sum(x['pixels'] < LEAST for x in self.pool), '| asked', len(self.asked), 'on', len(of_pile), 'piles, partly covered', sum(x['fill'] < COVERED for x in self.asked), ', on piles taught nothing', sum(x['clean'] for x in self.asked))

    def detach(self):
        del self.policy.model.mask_head
        self.policy.model.picture_features = None

    def batch(self, rows, noisy=None):
        made = default_collate([dict(x['sample'], target_mask=torch.from_numpy(x['mask'])) for x in rows])
        made.update(images=self.colour(torch.tensor([x['number'] for x in rows])), noise_of=torch.arange(len(rows)))
        if noisy is not None:
            made['noisy'] = torch.full((len(rows),), noisy)
        return made

    def attach(self, rows):
        model = self.policy.model
        patches = torch.stack([x['patches'] for x in rows]).to(self.device).float()
        model.mask_head = self.head
        model.picture_features = torch.cat((torch.zeros_like(patches[:, :256]), patches), 1), torch.stack([x['tokens'] for x in rows]).to(self.device).float()

    def draw(self, count):
        return [self.pool[i] for i in self.rng.choice(len(self.pool), min(count, len(self.pool)), replace=False, p=self.rates)]

    def pass_of(self, rows, scale, action=1., to_base=0., noisy=None, box=1., depth=.8):
        """One pass with its gradients: of the plan's losses, if ``action``, and of the mask's."""
        self.attach(rows)
        self.policy.model.mask_to_base, self.policy.model.mask_to_images = to_base, 0.  # What the encoder gives is stored: nothing to teach there.
        try:
            return self.trainer.supervised_batch_losses(self.policy, self.batch(rows, noisy), self.config, self.device, 'blind', False, 1., action, box, .1, micro_batch_size=len(rows) + len(rows) % 2, accumulate_gradients=True, loss_scale=scale, depth=(.02, depth, 1., 1.))[0]
        finally:
            self.detach()

    def reads(self, rows, noisy=None):
        """What the head is given for these windows, without a gradient."""
        self.attach(rows)
        given = []
        hook = self.head.register_forward_pre_hook(lambda module, args: given.append(args))
        try:
            with torch.no_grad():
                self.trainer.supervised_batch_losses(self.policy, self.batch(rows, noisy), self.config, self.device, 'blind', False, 1., 1., 1., .1, micro_batch_size=len(rows) + len(rows) % 2)
        finally:
            hook.remove()
            self.detach()
        assert len(given) == 1
        return [x.detach() for x in given[0]]

    def alone(self, steps, stopped, size=16):
        began, losses = time.time(), []
        for step in range(steps):
            rows = self.draw(size)
            loss = mask_losses(self.head(*self.reads(rows, noisy=.75)), mask_target(torch.from_numpy(np.stack([x['mask'] for x in rows])).to(self.device))).mean()
            self.training.zero_grad()
            loss.backward()
            self.training.step()
            losses.append(float(loss.detach()))
            if stopped():
                break
        say('mask: the head alone', len(losses), 'steps', round(time.time() - began), 's, loss', round(float(np.mean(losses[:10])), 3), '->', round(float(np.mean(losses[-10:])), 3))

    def measure_share(self, rows, scale):
        """Called when all other parts have left their gradients: how much may the mask send, so that it is ``SHARE`` of theirs?"""
        size = lambda: float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in self.base if p.grad is not None)))
        before = [None if p.grad is None else p.grad.clone() for p in self.base]
        others = size()
        for p in self.base:
            p.grad = None
        self.pass_of(rows, scale, action=0., to_base=1., box=0., depth=0.)
        mine = size()
        for p, g in zip(self.base, before):
            p.grad = g
        self.training.zero_grad()
        self.ratios = (self.ratios + [mine / max(others, 1e-9)])[-3:]
        self.to_base = min(4., SHARE / max(float(np.median(self.ratios)), 1e-9))  # Above 1: a small loss that counts more, never more than SHARE of the others.
        say('mask: whole gradient against all others', round(self.ratios[-1], 3), '| share let through', round(self.to_base, 4))

    def judged(self):
        """On piles never taught: does the mask lie on the told piece? The plan it could read the answer from is nearly all noise."""
        found = []
        with torch.no_grad():
            for low in range(0, len(self.asked), 16):
                rows, chance = self.asked[low:low + 16], 0
                for draw in range(2):
                    torch.manual_seed(100 * low + draw)
                    if self.device == 'mps':
                        torch.mps.manual_seed(100 * low + draw)
                    chance = chance + self.head(*self.reads(rows, noisy=.95)).sigmoid().cpu() / 2
                truth = mask_target(torch.from_numpy(np.stack([x['mask'] for x in rows]))) > .5
                for x, marked, true in zip(rows, chance > .5, truth):
                    count, both = int(marked.sum()), int((marked & true).sum())
                    found.append((x, 'nothing' if count < MARKED else 'told' if both >= .5 * count else 'other', both / max(1, int((marked | true).sum()))))
        def of(which):
            own = [f for f in found if which(f[0])]
            return dict(told=round(float(np.mean([v == 'told' for _, v, _ in own])), 3), nothing=round(float(np.mean([v == 'nothing' for _, v, _ in own])), 3), overlap=round(float(np.mean([o for *_, o in own])), 3), of=len(own), piles=len({x['pile'] for x, *_ in own})) if own else None
        return dict(all=of(lambda x: True), partly_covered=of(lambda x: x['fill'] < COVERED), piles_taught_nothing=of(lambda x: x['clean']), to_base=round(self.to_base, 4))

    def step(self, share):
        self.training.step(share)
