"""Pauses out of the taught actions (Dec 31): where the planner's targets stand still, the answer goes on at once with what comes after.

A pause: three frames or more in which no target leaves STILL. One frame of it stays.
Not touched: the checks at the end (phases hold, rest, done, and a pause that lasts to the end of the recording),
GRIP frames of the grip before the hand lifts, and OPENING frames before the jaws let go at a goal
(05e6eddd, 30 places: 27 succeed whether they open 0.05 or 0.3 s after the piece stands).
On with ``dataset.cut_pauses``. Pictures, states and inputs stay as recorded; only the coming steps change.
"""

import numpy as np
import torch

from so101.trajectory_data import encode_actions

STILL, LEAST, GRIP, OPENING, SHUT = .25, 3, 9, 3, 4.  # Degrees or percent of the jaws; frames; frames; frames; percent.
CHECKS, PUTTING_DOWN = {'hold', 'rest', 'done'}, {'place', 'release'}
AHEAD = 200
FUTURE = ('future_box', 'future_visibility', 'future_box_known', 'future_depth_m', 'future_depth_valid', 'future_center_valid', 'future_shape_valid')
KNOWN = ('future_visibility', 'future_box_known', 'future_depth_valid', 'future_center_valid', 'future_shape_valid')


def runs(actions):
    """[(first, last)] of the stretches in which no target leaves STILL around the first frame."""
    found, at = [], 0
    while at < len(actions) - 1:
        off = np.abs(actions[at + 1:] - actions[at]).max(1) > STILL
        end = at + (int(np.argmax(off)) if off.any() else len(off))
        if end - at + 1 >= LEAST:
            found.append((at, end))
            at = end + 1
        else:
            at += 1
    return found


def kept(actions, phases, count=50):
    """Numbers of the frames that stay, at most ``count``."""
    actions = np.asarray(actions, float)
    stays = np.ones(len(actions), bool)
    for low, high in runs(actions):
        shut = actions[low, 5] < SHUT
        if high >= len(actions) - 1 or phases[low] in CHECKS:
            continue
        opens = phases[low] in PUTTING_DOWN and actions[high + 1:high + 10, 5].max() > actions[low, 5] + STILL
        stays[low + (OPENING if opens else GRIP if shut else 1):high + 1] = False
    return np.flatnonzero(stays)[:count]


def cut(sample, rows, index, normalization):
    """Changes the coming steps of ``sample``, whose window begins at ``rows[index]``. Returns the frames used, or None if nothing changed."""
    horizon = len(sample['action_is_pad'])
    later = rows[index:index + horizon + AHEAD]
    actions = np.asarray([row['action'] for row in later], np.float32)
    chosen = kept(actions, [str(row.get('phase', '')) for row in later], horizon)
    if len(chosen) == horizon and chosen[-1] == horizon - 1:
        return None
    full = np.r_[chosen, np.full(horizon - len(chosen), chosen[-1])].astype(int)
    sample['actions'] = torch.from_numpy(encode_actions(actions[full], np.asarray(rows[index]['previous_applied'], np.float32), normalization))
    pad = torch.arange(horizon) >= len(chosen)
    inside = torch.from_numpy(full < horizon)  # Later than the rendered window: no labels of where the piece is seen.
    at = torch.from_numpy(np.minimum(full, horizon - 1))
    sample['action_is_pad'] = sample['action_is_pad'][at] | pad
    for name in FUTURE:
        if name in sample:
            sample[name] = sample[name][at]
            if name in KNOWN and name != 'future_visibility':
                sample[name] = torch.where((inside & ~pad).reshape(-1, *[1] * (sample[name].ndim - 1)), sample[name], torch.zeros_like(sample[name]))
    return full
