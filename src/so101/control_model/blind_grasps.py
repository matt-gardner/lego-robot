"""Grasps that turn the hand before the piece can be seen: what such a window may still teach.

Direction and box do not say how a piece lies, so while it is out of view nothing gives a reason for the wrist's turn. A window
that begins there still teaches the way to the piece, since the hand's point lies on the axis of the wrist roll. The roll
itself is not taught: in these windows it has no share in the loss, the noised actions show a roll that stays where it is, so
that the other joints cannot read the turn from them, and what the turn does to the piece's direction and box is not taught either.

The files are ``{recording id: {"blind": bool, "seen": frame or null, "closes": frame or null}}``. ``seen`` is the first frame
in which the piece is well in view; without one the jaws' closing takes its place.
"""
import json
from pathlib import Path

import torch

from so101.trajectory_data import encode_actions

ROLL = 4


def first_good_frames(files, wanted=None):
    """``{recording id: frame}`` for the blind grasps: windows from this frame on are taught whole."""
    found = {}
    for file in files:
        for rid, row in json.loads(Path(file).read_text()).items():
            if not row['blind']:
                continue
            frame = row['closes'] if row['seen'] is None else row['seen']
            if type(frame) is not int or found.get(rid, frame) != frame:
                raise ValueError(f'{rid}: no frame, or two different ones')
            found[rid] = frame
    return found


def leave_out_the_roll(sample, blind, normalization):
    """Mark ``sample``; if it is ``blind``, change its targets as described above."""
    sample['roll_taught'] = torch.tensor(not blind)
    if blind:
        last = sample['history_action'][-1].numpy() * normalization['action_std'] + normalization['action_mean']
        still = encode_actions(last[None].repeat(len(sample['actions']), 0), last, normalization)
        sample['actions'][:, ROLL] = torch.from_numpy(still[:, ROLL]).to(sample['actions'].dtype)
        for name in ('future_center_valid', 'future_box_known'):
            sample[name] = torch.zeros_like(sample[name])
    return sample


def taught_joints(batch, valid):
    """``[window, step, joint]``: which targets of the six joints count. ``valid``: the steps that do."""
    taught = valid[:, :, None].expand(-1, -1, 6)
    if 'roll_taught' in batch:
        taught = taught.clone()
        taught[..., ROLL] &= batch['roll_taught'].to(valid.device)[:, None]
    return taught
