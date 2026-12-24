"""The learning step of RL from late starts: which episodes teach, how much, and the clipped policy loss.

An episode is a success or not. Episodes from one identical start form a group, and each is compared with its
group. The policy samples an action chunk in several denoising steps, each a Gaussian (``flow_rl``), so the
probability of what it did is known. The gradient of an episode is the sum over all its decisions.

Only the steps of a chunk that were carried out count. An action step attends only to earlier steps, so the later
ones cannot have changed what happened, and leaving them out is exact.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from so101.control_model.flow_rl import transition_distribution

JOINTS = 6  # The model's other action values exist only while denoising.


def advantages(groups):
    """Per episode, how much better it did than its group, in units of the group's spread.

    ``groups`` holds one list of successes per start; None marks an error, which is no outcome and gets 0. A group
    that all succeeded or all failed teaches nothing. Returns the values and the number of groups that teach.
    """
    values, mixed = [], 0
    for group in groups:
        known = np.array([outcome is not None for outcome in group], bool)
        success = np.array([bool(outcome) for outcome in group], float)
        value = np.zeros(len(group))
        if known.any() and 0 < success[known].mean() < 1:
            value[known] = (success[known] - success[known].mean()) / success[known].std()
            mixed += 1
        values.append(value)
    return values, mixed


def executed_log_prob(sample, mean, std, steps, final):
    """Log-probability per row of the first ``steps[row]`` action steps; in the ``final`` denoising step only of the joints."""
    counted = torch.arange(sample.shape[1], device=sample.device)[None] < steps[:, None]
    parts = -.5 * ((sample - mean) / std).square() - math.log(std) - .5 * math.log(2 * math.pi)
    if final:
        parts = parts[..., :JOINTS]
    return (parts * counted[..., None]).sum((1, 2))


@dataclass
class Path:
    """How a batch of action chunks was denoised. ``latents`` is [denoising steps + 1, rows, action steps, values]."""
    latents: torch.Tensor
    noise_scale: float

    def steps(self):
        count = len(self.latents) - 1
        for i in range(count):
            yield self.latents[i], self.latents[i + 1], 1. - i / count, 1. / count, i == count - 1

    def rows(self, which):
        return Path(self.latents[:, which], self.noise_scale)


@torch.no_grad()
def sample_path(velocity, shape, count, noise_scale, seeds, device):
    """Denoise one chunk per seed. A row's noise depends on its own seed only, not on the batch it is in."""
    if noise_scale <= 0:
        raise ValueError('exploration needs a positive noise scale')
    sources = [torch.Generator().manual_seed(int(seed)) for seed in seeds]
    noise = torch.stack([torch.randn((count + 1, *shape), generator=source) for source in sources], 1).to(device)
    latents = [noise[0]]
    for i in range(count):
        time = torch.full((len(seeds),), 1. - i / count, device=device)
        mean, std = transition_distribution(latents[-1], velocity(latents[-1], time), 1. - i / count, 1. / count, noise_scale)
        latents.append(mean + std * noise[i + 1])
    return Path(torch.stack(latents), noise_scale)


def log_probs(velocity, path, steps):
    """One row of log-probabilities per denoising step, yielded in turn so that each can be used and freed."""
    for latent, following, time, size, final in path.steps():
        mean, std = transition_distribution(latent, velocity(latent, torch.full((len(latent),), time, device=latent.device)), time, size, path.noise_scale)
        yield executed_log_prob(following, mean, std, steps, final)


@torch.no_grad()
def current_log_probs(velocity, path, steps):
    """The probabilities before an update. Take them in the same batches as the update, so its ratio starts at 1."""
    return torch.stack(list(log_probs(velocity, path, steps)))


def clipped_losses(new, old, advantage, clip):
    """Loss per row of one denoising step. Gaining from a ratio outside ``1 +- clip`` is not rewarded further."""
    ratio = (new - old).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage), ratio.detach()


def policy_backward(velocity, path, steps, old, advantage, clip, scale):
    """Add the gradient of one batch of decisions, ``scale`` times the sum of their losses. Returns loss and ratios.

    ``velocity`` may keep a shared prefix whose gradient is finished at the end, as the model's own does.
    """
    from so101.control_model.flow_rl import finish_velocity_backward

    total, ratios = 0., []
    for now, before in zip(log_probs(velocity, path, steps), old, strict=True):
        losses, ratio = clipped_losses(now, before, advantage, clip)
        loss = losses.sum() * scale
        if not torch.isfinite(loss):
            raise FloatingPointError('the policy loss is not finite')
        loss.backward()
        total += float(loss.detach())
        ratios.append(ratio)
    finish_velocity_backward(velocity)
    return total, torch.stack(ratios)
