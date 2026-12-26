"""Parts of a short training round: a learning rate that falls within it, and the average of its last weights."""
from contextlib import contextmanager
import math

import torch


def falling_rate(step, start, stop, high, low, hold=0.):
    """The learning rate of ``step`` in a round that follows step ``start`` and ends with step ``stop``: ``high`` for the share ``hold`` of the round, then down to ``low`` along half a cosine."""
    if not (start < stop and 0 < low <= high and math.isfinite(high) and 0 <= hold < 1):
        raise ValueError('a falling learning rate needs start < stop, 0 < low <= high and a hold below 1')
    begin = start + round(hold * (stop - start))
    done = min(max((step - begin - 1) / max(stop - begin - 1, 1), 0.), 1.)
    return low + (high - low) * (1 + math.cos(math.pi * done)) / 2


def became_worse(first, last, error=None, grasps=None, unsteady=None):
    """Why a round should end, from its first scoring and its last one; None if it may go on.

    ``error`` and ``grasps`` are degrees that the arm's error on ordinary windows, or on those of grasps, may rise. ``unsteady`` is
    how many times the first value the turn may spread between draws of one state (``same_state.SteadyTurn``): a policy that
    learned "turn" without seeing which way draws a random one.
    """
    if error is not None and last['action_error']['arm_degrees'] > first['action_error']['arm_degrees'] + error:
        return f"the error on ordinary windows rose from {first['action_error']['arm_degrees']:.2f} to {last['action_error']['arm_degrees']:.2f} degrees"
    before, after = (m['action_error'].get('by_command', {}).get('grasp', {}).get('arm_degrees') for m in (first, last))
    if 'grasps_by_view' in first and 'grasps_by_view' in last:  # Where the piece is not seen yet a turn by heart scores well; only from then on it says something.
        before, after = (m['grasps_by_view']['seen']['arm_degrees'] for m in (first, last))
    if grasps is not None:
        if before is None or after is None:
            raise ValueError('the scores have no grasps')
        if after > before + grasps:
            return f'the error of ordinary grasps rose from {before:.2f} to {after:.2f} degrees'
    if unsteady is not None:
        spreads = [[panel['steady']['spread_deg'] for name, panel in m.items() if name.startswith('panel ') and 'steady' in panel] for m in (first, last)]
        if not spreads[0] or len(spreads[0]) != len(spreads[1]):
            raise ValueError('the scores have no panel of steady turns')
        for one, other in zip(*spreads):
            if other[1] > one[1] * unsteady:  # After a second.
                return f'the turn of well turned hands spreads by {other[1]:.1f} degrees after a second, at first {one[1]:.1f}'
    return None


class RunningAverage:
    """The mean of the trained weights over about the last ``steps`` steps: a plain mean first, then older steps fade. Training goes on from the weights themselves."""

    def __init__(self, policy, steps, start, saved=None):
        if steps < 2:
            raise ValueError('an average needs two steps or more')
        self.steps, self.start, self.count = steps, start, 0
        self.own = {name: p for name, p in policy.named_parameters() if p.requires_grad}
        self.mean = {name: p.detach().clone() for name, p in self.own.items()}
        if saved is not None and (saved['start'], saved['steps']) == (start, steps):  # The same round goes on; another round begins its own.
            if saved['mean'].keys() != self.mean.keys():
                raise ValueError('the saved average belongs to another model')
            self.count = saved['count']
            with torch.no_grad():
                for name, value in saved['mean'].items():
                    self.mean[name].copy_(value.to(self.mean[name].device))

    @torch.no_grad()
    def update(self):
        self.count += 1
        share = max(1 / self.count, 2 / (self.steps + 1))
        for name, p in self.own.items():
            self.mean[name].lerp_(p.detach(), share)

    def state(self):
        return dict(start=self.start, steps=self.steps, count=self.count, mean={name: value.cpu() for name, value in self.mean.items()})

    @contextmanager
    def in_place(self):
        """The model holds the average inside, and exactly its own weights again afterwards."""
        kept = {name: p.detach().cpu().clone() for name, p in self.own.items()}
        try:
            with torch.no_grad():
                for name, p in self.own.items():
                    p.copy_(self.mean[name])
            yield
        finally:
            with torch.no_grad():
                for name, p in self.own.items():
                    p.copy_(kept[name].to(p.device))
