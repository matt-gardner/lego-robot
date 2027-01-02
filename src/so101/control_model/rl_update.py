"""The learning step of RL from late starts: which episodes teach, how much, and the clipped policy loss.

An episode is a success or not. Episodes from one identical start form a group, and each is compared with its
group. The policy samples an action chunk in several denoising steps, each a Gaussian (``flow_rl``), so the
probability of what it did is known. The gradient of an episode is the sum over all its decisions.

Only the steps of a chunk that were carried out count. An action step attends only to earlier steps, so the later
ones cannot have changed what happened, and leaving them out is exact.
"""
from dataclasses import dataclass
import copy
import gc
import math
import time

import numpy as np
import torch

from so101.control_model.flow_rl import transition_distribution

JOINTS = 6  # The model's other action values exist only while denoising.
SOME = 17  # Gradients are compared at every 17th number of the weights. No divisor of a layer's width, or only a few columns would be looked at.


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


def length_advantages(groups, references, weight):
    """Per episode of a group that succeeded throughout, how much less time it wasted than its group, times ``weight``.

    ``groups`` holds one list of durations per start, or None for a group that did not succeed throughout;
    ``references`` the duration of the recording from there. Up to that nothing is wasted, so being faster gains
    nothing. Not divided by the spread: small differences are to count little. Returns the values and time ratios.
    """
    values, ratios = [], []
    for times, reference in zip(groups, references, strict=True):
        ratio = None if times is None else np.asarray(times, float) / reference
        wasted = None if ratio is None else np.clip(ratio - 1, 0, 1)
        values.append(None if ratio is None or not wasted.any() else weight * (wasted.mean() - wasted))
        ratios.append(ratio)
    return values, ratios


def executed_log_prob(sample, mean, std, steps, final):
    """Log-probability per row of the first ``steps[row]`` action steps; in the ``final`` denoising step only of the joints."""
    counted = torch.arange(sample.shape[1], device=sample.device)[None] < steps[:, None]
    return (step_log_prob(sample, mean, std, final) * counted).sum(1)


def step_log_prob(sample, mean, std, final):
    """Log-probability of every action step of every row, ``[rows, action steps]``."""
    parts = -.5 * ((sample - mean) / std).square() - math.log(std) - .5 * math.log(2 * math.pi)
    return (parts[..., :JOINTS] if final else parts).sum(-1)


@dataclass
class Path:
    """How a batch of action chunks was denoised. ``latents`` is [denoising steps + 1, rows, action steps, values]."""
    latents: torch.Tensor
    noise_scale: float
    probs: torch.Tensor = None  # As it was drawn: the log-probability of each action step, [denoising steps, rows, action steps].

    def steps(self):
        count = len(self.latents) - 1
        for i in range(count):
            yield self.latents[i], self.latents[i + 1], 1. - i / count, 1. / count, i == count - 1

    def rows(self, which):
        return Path(self.latents[:, which], self.noise_scale, None if self.probs is None else self.probs[:, which])


@torch.no_grad()
def sample_path(velocity, shape, count, noise_scale, seeds, device):
    """Denoise one chunk per seed. A row's noise depends on its own seed only, not on the batch it is in."""
    if noise_scale <= 0:
        raise ValueError('exploration needs a positive noise scale')
    sources = [torch.Generator().manual_seed(int(seed)) for seed in seeds]
    noise = torch.stack([torch.randn((count + 1, *shape), generator=source) for source in sources], 1).to(device)
    latents, probs = [noise[0]], []
    for i in range(count):
        time = torch.full((len(seeds),), 1. - i / count, device=device)
        mean, std = transition_distribution(latents[-1], velocity(latents[-1], time), 1. - i / count, 1. / count, noise_scale)
        latents.append(mean + std * noise[i + 1])
        probs.append(step_log_prob(latents[-1], mean, std, i == count - 1))
    return Path(torch.stack(latents), noise_scale, torch.stack(probs))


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
    """Add the gradient of one batch of decisions, ``scale`` times the sum of their losses. Returns loss, ratios and log-probs.

    ``velocity`` may keep a shared prefix whose gradient is finished at the end, as the model's own does. Without
    ``old`` the weights are still those that acted, and what is computed here is itself the old probability.
    """
    from so101.control_model.flow_rl import finish_velocity_backward

    total, ratios, found = 0., [], []
    for i, now in enumerate(log_probs(velocity, path, steps)):
        losses, ratio = clipped_losses(now, now.detach() if old is None else old[i], advantage, clip)
        loss = losses.sum() * scale
        if not torch.isfinite(loss):
            raise FloatingPointError('the policy loss is not finite')
        loss.backward()
        total += float(loss.detach())
        ratios.append(ratio)
        found.append(now.detach())
    finish_velocity_backward(velocity)
    return total, torch.stack(ratios), torch.stack(found)


def _held():
    """Graphics memory of this process, with what is only kept for reuse. Right after a step this is about its peak."""
    return torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0


def tidy(limit=12 * 2 ** 30):
    """Give unused graphics memory back once the process holds more than ``limit``. Batches of many sizes pile it up otherwise."""
    if _held() > limit:
        torch.mps.empty_cache()


class Learner:
    """One policy, its optimizer and the rule for taking an update back.

    ``velocity(samples)`` gives the denoising function for a batch of samples, ``sft_loss()`` the loss of a fresh SFT
    batch, or its value alone after adding the gradient itself. An update is one optimizer step on all episodes of mixed groups together. Afterwards the change of every
    decision's log-probability is measured; if it is on average larger than ``most_change``, the step is undone and
    the learning rate halved, up to ``tries`` times with the same gradient. ``rates`` are compared on the first one.
    """

    def __init__(self, parameters, velocity, sft_loss, learning_rate, clip=.2, most_change=.5, gradient_clip=1., batch=16, device='cpu', settle=3,
                 sft_share=1., most_decisions=None, seed=0, tries=1, rates=(), phase=lambda name: None, length_weight=0.):
        self.length_weight = length_weight  # Of time wasted in groups that succeeded throughout; 0 leaves those out.
        self.phase = phase  # Told the name of each part of an update as it begins.
        self.waits, self.at_step = (30, 60, 120, 240), None  # Seconds before an update that ran out of memory is tried again.
        self.tries, self.rates = tries, tuple(rates)
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.velocity, self.sft_loss, self.clip, self.most_change = velocity, sft_loss, clip, most_change
        self.gradient_clip, self.batch, self.device, self.settle = gradient_clip, batch, device, settle
        self.optimizer = torch.optim.AdamW(self.parameters, lr=learning_rate, weight_decay=1e-10)
        self.sft_weight, self.sizes, self.undone, self.last_rows = None, [], 0, []
        self.between = lambda: None  # Other work, done between two batches of the gradient, while the weights stand still.
        self.most_stale, self.most_outside = .05, 1.  # A step that puts more than this share of the probabilities outside the clip is taken back and repeated at half the rate.
        self.use_stored, self.stored, self.apart = False, None, []  # Whether the probability a decision was drawn with is the old one; else what the present weights give it, right only if they acted.
        self.sft_share, self.most_decisions, self.rng = sft_share, most_decisions, np.random.default_rng(seed)

    def _decisions(self, episode, value):
        """All decisions of an episode, or a random few that count for more, so that the gradient is right on average."""
        rows, most = episode.decisions, self.most_decisions
        if most is None or len(rows) <= most:
            return [(row, value) for row in rows]
        return [(rows[i], value * len(rows) / most) for i in sorted(self.rng.choice(len(rows), most, replace=False))]

    def sft_step(self):
        """One step on an SFT batch alone, for the control run."""
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.sft_loss()
        if loss.requires_grad:
            loss.backward()
        total = float(torch.nn.utils.clip_grad_norm_(self.parameters, self.gradient_clip))
        if not math.isfinite(total):
            raise FloatingPointError('the gradient is not finite')
        self.optimizer.step()
        return dict(sft_loss=float(loss.detach()), gradient_norm=total, applied=True)

    def state(self):
        return dict(optimizer=self.optimizer.state_dict(), sft_weight=self.sft_weight, sizes=self.sizes, undone=self.undone, rng=self.rng.bit_generator.state, rates=self.rates)

    def restore(self, state):
        self.rates = tuple(state.get('rates', ()))
        self.optimizer.load_state_dict(state['optimizer'])
        self.sft_weight, self.sizes, self.undone = state['sft_weight'], list(state['sizes']), state['undone']
        self.rng.bit_generator.state = state['rng']

    def _batches(self, rows, noise_scale, between=lambda: None):
        """Always ``self.batch`` rows: the last batch is filled up with a repeated row of advantage 0, which adds no gradient."""
        for at in range(0, len(rows), self.batch):
            between()
            tidy()
            some = rows[at:at + self.batch]
            some = [*some, *[(some[-1][0], 0.)] * (self.batch - len(some))]
            latents = torch.stack([row['latents'] for row, _ in some], 1).to(self.device)
            self.stored = None
            if all('probs' in row for row, _ in some):  # What the weights that acted gave it; they may be older than these.
                self.stored = torch.stack([row['probs'][:, :row['rows']].sum(1) for row, _ in some], 1).to(self.device)
            yield (self.velocity([row['sample'] for row, _ in some]), Path(latents, noise_scale), torch.tensor([row['rows'] for row, _ in some], device=self.device),
                   torch.tensor([value for _, value in some], dtype=torch.float32, device=self.device))

    def _norm(self):
        found = [torch.linalg.vector_norm(p.grad.float()) for p in self.parameters if p.grad is not None]
        return float(torch.linalg.vector_norm(torch.stack(found))) if found else 0.  # None: RL without lessons in its step.

    def _gradient(self, rows, noise_scale, scale):
        """Add the gradient of ``rows``. Returns the loss, the log-probabilities of every batch and the most memory held."""
        loss, found, peak = 0., [], 0
        for velocity, path, steps, advantage in self._batches(rows, noise_scale, self.between):
            stored = self.stored
            part, _, now = policy_backward(velocity, path, steps, stored if self.use_stored else None, advantage, self.clip, scale)
            if stored is not None:
                self.apart.append((now - stored)[:, advantage != 0].flatten().cpu())
            peak = max(peak, _held())
            loss, found = loss + part, [*found, now]
        return loss, found, peak

    def _apart_from_stored(self, rows, noise_scale):
        """How far the present weights are from the probabilities the tries were drawn with: mean change and share outside the clip."""
        moved = []
        with torch.no_grad():
            for i, (velocity, path, steps, _) in enumerate(self._batches(rows, noise_scale)):
                if self.stored is None:
                    raise ValueError('several steps need the probabilities the tries were drawn with')
                moved.append((current_log_probs(velocity, path, steps) - self.stored)[:, :len(rows) - i * self.batch].flatten())
        moved = torch.cat(moved)
        return (float(moved.abs().mean()) if torch.isfinite(moved).all() else math.inf), float(((moved.exp() - 1).abs() > self.clip).float().mean())

    @torch.no_grad()
    def now_probs(self, noise_scale):
        """What the present weights give the decisions last learned from, batch by batch."""
        return [current_log_probs(velocity, path, steps) for velocity, path, steps, _ in self._batches(self.last_rows, noise_scale)]

    @torch.no_grad()
    def moved_since(self, before, noise_scale):
        """How far the weights have gone from ``now_probs`` of earlier, on the same decisions: mean change and share outside the clip."""
        moved = torch.cat([(now - then)[:, :len(self.last_rows) - i * self.batch].flatten() for i, (now, then) in enumerate(zip(self.now_probs(noise_scale), before, strict=True))])
        return dict(change_mean=round(float(moved.abs().mean()), 6), ratio_outside_clip=round(float(((moved.exp() - 1).abs() > self.clip).float().mean()), 6))

    def _each_apart(self, rows, noise_scale):
        """Per row the largest and the mean change from the probability it was drawn with, and the share outside the clip."""
        found = []
        with torch.no_grad():
            for i, (velocity, path, steps, _) in enumerate(self._batches(rows, noise_scale)):
                if self.stored is None:
                    raise ValueError('several steps need the probabilities the tries were drawn with')
                moved = (current_log_probs(velocity, path, steps) - self.stored)[:, :len(rows) - i * self.batch]
                found.append(torch.stack([moved.abs().amax(0), moved.abs().mean(0), ((moved.exp() - 1).abs() > self.clip).float().mean(0)], 1).cpu())
        return torch.cat(found).numpy()

    def several(self, groups, noise_scale, passes=3, parts=4, enough=.15, too_far=.2, least=None, most_apart=None, halves=None):
        """Several steps on the same tries. The old probability is always the one a decision was drawn with, so the clip holds for all steps together.

        Every try counts the same, however long it is: its value is shared among its decisions. After each pass the
        share of probabilities outside the clip is measured on all rows: from ``enough`` on it ends, and a pass that
        ends above ``too_far`` is taken back. If that was the first, it is repeated at half the rate, up to three times,
        or the tries would have been played for nothing. Each step has the SFT loss in it, as in ``update``.
        ``least``: no further pass once the mean change has reached this. ``most_apart``: a decision whose stored probability is further
        than this from what the weights that played give it now is left out (one batch of cycle 3 of grpo-1 was); ``left_out`` keeps them.
        ``halves``: 0 or 1 for each group. Then ``halves_alike`` says how alike the gradients of the two halves are (cosine; 0: nothing in common). It changes nothing in what is learned.
        """
        values, mixed = advantages([[episode.success for episode in group] for group in groups])
        chosen = [(episode, float(value)) for group, some in zip(groups, values, strict=True) for episode, value in zip(group, some, strict=True) if value and len(episode.decisions)]
        report = dict(groups=len(groups), mixed=mixed, tries=len(chosen), applied=False, passes=[], learning_rate=self.optimizer.param_groups[0]['lr'])
        if not chosen:
            return dict(report, decisions=0, why='no try has a value')
        usual, rows, names = float(np.mean([len(episode.decisions) for episode, _ in chosen])), [], []
        for episode, value in chosen:
            here, most = episode.decisions, min(len(episode.decisions), self.most_decisions or len(episode.decisions))
            own = sorted(self.rng.choice(len(here), most, replace=False))
            rows += [(here[i], value * usual / most) for i in own]
            names += [(episode.name, int(i)) for i in own]
        group_of = {id(episode): g for g, group in enumerate(groups) for episode in group}
        half = np.repeat([0 if halves is None else halves[group_of[id(episode)]] for episode, _ in chosen], [min(len(episode.decisions), self.most_decisions or len(episode.decisions)) for episode, _ in chosen])
        apart_sums = [0., 0.]  # The gradients of the two halves of the starts, each at every ``SOME``-th number, over all steps of the first pass.
        some = lambda: torch.cat([(torch.zeros_like(p.flatten()[::SOME]) if p.grad is None else p.grad.flatten()[::SOME]).detach().float() for p in self.parameters])
        self.phase('compare')
        self.left_out = []
        if most_apart is None:
            before = self._apart_from_stored(rows, noise_scale)
        else:
            apart = self._each_apart(rows, noise_scale)
            good = apart[:, 0] <= most_apart  # Not a number: left out too.
            self.left_out = [dict(rows[i][0], attempt=names[i][0], decision=names[i][1], apart=float(apart[i, 0])) for i in np.flatnonzero(~good)]
            report.update(left_out=[[*names[i], round(float(apart[i, 0]), 3)] for i in np.flatnonzero(~good)])
            if (~good).mean() > self.most_stale:
                return dict(report, decisions=len(rows), why=f'not applied: {(~good).mean():.0%} of the decisions do not fit the probabilities they were drawn with')
            rows = [row for row, fits in zip(rows, good, strict=True) if fits]
            half = half[good]
            before = float(apart[good, 1].mean()), float(apart[good, 2].mean())
        report.update(decisions=len(rows))
        self.last_rows = rows
        report.update(stored_apart_mean=before[0], stored_outside_clip=before[1])
        if before[1] > self.most_stale:
            return dict(report, why=f'not applied: {before[1]:.0%} of the probabilities the tries were drawn with are outside the clip')
        parts = max(1, min(parts, len(rows) // self.batch or 1))
        done = halved = 0
        while True:
            kept = [parameter.detach().clone() for parameter in self.parameters], copy.deepcopy(self.optimizer.state_dict())
            order, losses, norms = self.rng.permutation(len(rows)) if parts > 1 else np.arange(len(rows)), [], []
            for own in np.array_split(order, parts):
                self.optimizer.zero_grad(set_to_none=True)
                self.phase('gradient')
                total, before_it = 0., 0.
                for which in ((None,) if halves is None else (0, 1)):  # The same rows and the same sum; only their order differs, so that each half can be read off.
                    here = own if which is None else own[half[own] == which]
                    for velocity, path, steps, advantage in self._batches([rows[i] for i in here], noise_scale, self.between):
                        total += policy_backward(velocity, path, steps, self.stored, advantage, self.clip, parts / len(chosen))[0]
                    if which is not None and not done and not halved:
                        so_far = some()
                        apart_sums[which] = apart_sums[which] + so_far - before_it
                        before_it = so_far
                policy_norm, gradients = self._norm(), [None if p.grad is None else p.grad.detach().clone() for p in self.parameters]
                self.optimizer.zero_grad(set_to_none=True)
                tidy(0)
                self.phase('sft')
                sft = self.sft_loss()
                if sft.requires_grad:
                    sft.backward()
                sft_norm = self._norm()
                if self.sft_weight is None:
                    self.sizes.append(self.sft_share * policy_norm / max(sft_norm, 1e-12))
                weight = self.sft_weight if self.sft_weight is not None else sum(self.sizes) / len(self.sizes)
                if len(self.sizes) >= self.settle:
                    self.sft_weight = weight
                for parameter, gradient in zip(self.parameters, gradients, strict=True):
                    if parameter.grad is not None:
                        parameter.grad.mul_(weight)
                    if gradient is not None:
                        parameter.grad = gradient if parameter.grad is None else parameter.grad.add_(gradient)
                del gradients
                size = float(torch.nn.utils.clip_grad_norm_(self.parameters, self.gradient_clip))
                if not (math.isfinite(size) and math.isfinite(total)):
                    self._back(*kept)
                    raise FloatingPointError('the gradient is not finite')
                self.optimizer.step()
                losses.append(total)
                norms.append([policy_norm, sft_norm])
            self.optimizer.zero_grad(set_to_none=True)
            self.phase('compare')
            change, outside = self._apart_from_stored(rows, noise_scale)
            back = outside > too_far or not math.isfinite(change)
            report['passes'].append(dict(change_mean=change, ratio_outside_clip=outside, policy_loss=float(np.mean(losses)), norms=np.mean(norms, 0).round(4).tolist(), taken_back=back))
            if back:
                self._back(*kept)
                if report['applied'] or halved == 3:
                    break
                halved += 1  # Nothing learned yet: the first pass again, at half the rate, which stays.
                for group in self.optimizer.param_groups:
                    group['lr'] /= 2
                report.update(learning_rate=self.optimizer.param_groups[0]['lr'])
                continue
            done += 1
            report.update(applied=True, change_mean=change, ratio_outside_clip=outside, steps=done * parts, sft_weight=weight)
            if outside >= enough or done == passes or least is not None and change >= least:
                break
        if halves is not None and 0 < half.sum() < len(half):
            state = self.optimizer.state_dict()['state']
            size = torch.cat([(state[i]['exp_avg_sq'].flatten()[::SOME].sqrt() if i in state else torch.zeros_like(p.flatten()[::SOME])).float() for i, p in enumerate(self.parameters)]).to(apart_sums[0].device)
            units = dict(gradient=torch.ones_like(size), step=torch.where(size > 0, 1 / size.clamp(min=1e-12), torch.zeros_like(size)))  # ``step``: in the optimizer's units.
            report['halves_alike'] = {name: round(float(torch.nn.functional.cosine_similarity(apart_sums[0] * unit, apart_sums[1] * unit, dim=0)), 5) for name, unit in units.items()}
        return report

    def _back(self, values, memory):
        with torch.no_grad():
            for parameter, value in zip(self.parameters, values, strict=True):
                parameter.copy_(value)
        self.optimizer.load_state_dict(memory)

    def update(self, groups, noise_scale, references=None):
        """One update, tried again from the same state if the graphics memory runs out, as it may when other programs share it.

        A lost command buffer can show up as numbers that are not finite instead of as an error, so those count too.
        """
        before = self.rng.bit_generator.state, list(self.sizes), self.sft_weight, self.rates
        for attempt, wait in enumerate((*self.waits, None)):
            self.at_step = None
            try:
                report = self._update(groups, noise_scale, references)
                return dict(report, memory_errors=attempt)
            except (RuntimeError, FloatingPointError) as error:
                if wait is None or not (isinstance(error, FloatingPointError) or 'memory' in str(error).lower()):
                    raise
                print(f'the update ran out of memory, again in {wait} s: {str(error)[:200]}', flush=True)
            if self.at_step is not None:  # The step may have been taken, or half taken.
                with torch.no_grad():
                    for parameter, value in zip(self.parameters, self.at_step[0], strict=True):
                        parameter.copy_(value)
                self.optimizer.load_state_dict(copy.deepcopy(self.at_step[1]))
            self.at_step = None
            self.rng.bit_generator.state, self.sizes, self.sft_weight, self.rates = before[0], list(before[1]), before[2], before[3]
            self.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            tidy(0)
            time.sleep(wait)

    def _update(self, groups, noise_scale, references=None):
        """``groups`` holds the episodes of one start each, ``references`` the recordings' durations. Returns what happened, ready for a log.

        Time wasted in groups that succeeded throughout is a part of its own, added to the finished gradient of the
        mixed groups and divided by the same number of episodes. So it cannot change what the mixed ones contribute.
        """
        values, mixed = advantages([[episode.success for episode in group] for group in groups])
        rows = [pair for group, some in zip(groups, values, strict=True) for episode, value in zip(group, some, strict=True) if value for pair in self._decisions(episode, float(value))]
        self.apart = []
        report = dict(groups=len(groups), mixed=mixed, decisions=len(rows), applied=False, undone=False)
        episodes, length_rows = sum(int(bool(value)) for some in values for value in some), []
        if self.length_weight:
            times = [[episode.outcome['episode_s'] for episode in group] if all(episode.success for episode in group) else None for group in groups]
            wasted, ratios = length_advantages(times, references, self.length_weight)
            used = [(group, some, ratio) for group, some, ratio in zip(groups, wasted, ratios, strict=True) if some is not None and some.any()]
            length_rows = [pair for group, some, _ in used for episode, value in zip(group, some, strict=True) if value for pair in self._decisions(episode, float(value))]
            episodes = episodes or sum(int(bool(value)) for _, some, _ in used for value in some)
            succeeded = [ratio for ratio in ratios if ratio is not None]
            report.update(all_success=len(succeeded), all_success_time_ratio=float(np.mean(succeeded)) if succeeded else None, length_groups=len(used),
                          length_time_ratio=float(np.mean([ratio for _, _, ratio in used])) if used else None, length_decisions=len(length_rows), length_norm=0., length_share=0., length_of_total=0.)
        if not rows and not length_rows:
            return dict(report, why='no group had both successes and failures' + (' or wasted time' if self.length_weight else ''))
        parts = [part for part in (rows, length_rows) if part]
        self.optimizer.zero_grad(set_to_none=True)
        self.phase('gradient')
        tidy(0)  # What playing the episodes left behind.
        loss, before, peak, clock = 0., [], _held(), [time.perf_counter()]
        policy_norm, kept, extra = 0., [None] * len(self.parameters), None
        for part in parts:
            added, found, most = self._gradient(part, noise_scale, 1 / episodes)
            peak, before, norm = max(peak, most), [*before, *found], self._norm()  # Reading a number waits for the GPU, so the times are real.
            here = [None if p.grad is None else p.grad.detach().clone() for p in self.parameters]
            if part is rows:
                loss, policy_norm, kept = added, norm, here
            else:
                extra = here
                report.update(length_norm=norm, length_share=norm / policy_norm if policy_norm else None)
            del here
            self.optimizer.zero_grad(set_to_none=True)
        clock.append(time.perf_counter())
        if self.apart:  # Drawn against computed anew: rounding only if the same weights acted, else how far they have moved since.
            apart = torch.cat(self.apart)
            report.update(stored_apart_mean=float(apart.abs().mean()), stored_apart_most=float(apart.abs().max()), stored_outside_clip=float(((apart.exp() - 1).abs() > self.clip).float().mean()))
            if report['stored_outside_clip'] > self.most_stale:  # Drawn by weights too far from these: a few extreme ratios would make the step.
                self.optimizer.zero_grad(set_to_none=True)
                return dict(report, policy_norm=policy_norm, why=f"not applied: {report['stored_outside_clip']:.0%} of the probabilities the tries were drawn with are outside the clip")
        tidy(0)
        self.phase('sft')
        sft = self.sft_loss()
        if sft.requires_grad:  # Otherwise its gradient is there already.
            sft.backward()
        peak = max(peak, _held())
        sft_norm = self._norm()
        clock.append(time.perf_counter())
        if self.sft_weight is None:  # The SFT gradient gets ``sft_share`` times the policy gradient's size, from the first few updates.
            self.sizes.append(self.sft_share * (policy_norm or report['length_norm']) / max(sft_norm, 1e-12))
        weight = self.sft_weight if self.sft_weight is not None else sum(self.sizes) / len(self.sizes)
        if len(self.sizes) >= self.settle:
            self.sft_weight = weight
        for parameter, gradient in zip(self.parameters, kept, strict=True):
            if parameter.grad is not None:
                parameter.grad.mul_(weight)
            if gradient is not None:
                parameter.grad = gradient if parameter.grad is None else parameter.grad.add_(gradient)
        del kept, gradient  # Another whole copy of the model.
        if extra is not None:
            # How much of the whole each part makes up: its projection on the sum. These add up to 1, and the limit on the norm keeps them.
            along = whole = 0.
            for parameter, gradient in zip(self.parameters, extra, strict=True):
                if gradient is not None:
                    parameter.grad = gradient.clone() if parameter.grad is None else parameter.grad.add_(gradient)
                    along += (gradient.float() * parameter.grad.float()).sum()
                if parameter.grad is not None:
                    whole += parameter.grad.float().square().sum()
            report.update(length_of_total=float(along / whole))
            del gradient
        del extra
        tidy()
        total = float(torch.nn.utils.clip_grad_norm_(self.parameters, self.gradient_clip))
        if not math.isfinite(total):
            raise FloatingPointError('the gradient is not finite')
        self.phase('step_and_replay')
        old = [parameter.detach().clone() for parameter in self.parameters]
        memory = copy.deepcopy(self.optimizer.state_dict())
        self.at_step = old, memory

        def go(rate):
            for group in self.optimizer.param_groups:
                group['lr'] = rate
            self.optimizer.step()
            with torch.no_grad():
                batches = ((len(part) - i * self.batch, batch) for part in parts for i, batch in enumerate(self._batches(part, noise_scale)))
                moved = torch.cat([(current_log_probs(velocity, path, steps) - found)[:, :real].flatten()
                                   for (real, (velocity, path, steps, _)), found in zip(batches, before, strict=True)])
            change, ratio = moved.abs(), moved.exp()
            size = float(change.mean()) if torch.isfinite(change).all() else math.inf
            tried.append(dict(learning_rate=rate, change_mean=size, change_90=float(np.percentile(change.float().cpu().numpy(), 90)), ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
                              ratio_outside_clip=float(((ratio - 1).abs() > self.clip).float().mean())))
            return size

        def back():
            with torch.no_grad():
                for parameter, value in zip(self.parameters, old, strict=True):
                    parameter.copy_(value)
            self.optimizer.load_state_dict(copy.deepcopy(memory))  # The optimizer goes on in what it is given.

        tried, rate = [], self.optimizer.param_groups[0]['lr']
        if self.rates:  # Once, on the first gradient: the largest rate that stays within half of what is allowed.
            found_rates = {}
            for candidate in sorted(self.rates):
                found_rates[candidate] = go(candidate)
                back()
            rate = max((candidate for candidate, size in found_rates.items() if size <= self.most_change / 2), default=min(self.rates))
            report.update(rates=tried[:])
            self.rates, tried = (), []
        for attempt in range(self.tries):  # The gradient costs minutes, another step with it half a minute.
            size = go(rate)
            kept = size <= self.most_change and tried[-1]['ratio_outside_clip'] <= self.most_outside
            if kept:
                break
            back()
            rate /= 2
        for group in self.optimizer.param_groups:
            group['lr'] = rate
        clock.append(time.perf_counter())
        report.update({key: tried[-1][key] for key in tried[-1]}, memory_gb=max(peak, _held()) / 1e9,
                      gradient_s=clock[1] - clock[0], sft_s=clock[2] - clock[1], step_and_replay_s=clock[3] - clock[2], tried=tried,
                      policy_loss=loss, sft_loss=float(sft.detach()), policy_norm=policy_norm, sft_norm=sft_norm, sft_weight=weight, gradient_norm=total, next_learning_rate=rate)
        if not kept:
            self.undone += 1
            return dict(report, undone=True, restored=all(torch.equal(parameter, value) for parameter, value in zip(self.parameters, old, strict=True)))
        return dict(report, applied=True)
