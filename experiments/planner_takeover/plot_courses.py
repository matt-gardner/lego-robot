"""Height, slip and jaw forces of attempts, with both verdicts. usage: plot_courses.py OUT.png TITLE COURSE.npz=LABEL@OFFICIAL,SECOND ...  (seconds from the policy's start, or -)"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

items = sys.argv[3:]
figure, axes = plt.subplots(3, len(items), figsize=(4.6 * len(items), 7.2), sharex='col', squeeze=False)
for column, item in enumerate(items):
    path, _, rest = item.partition('=')
    label, _, verdicts = rest.partition('@')
    with np.load(path) as file:
        lift, held, force, listed = file['lift_m'] * 1e3, file['in_hand_m'] * 1e3, file['jaw_force_n'], file['in_list']
        extra = int(file['held_from']) if 'held_from' in file.files else len(lift)
    up = np.flatnonzero(lift >= 10)
    first = max(0, (up[0] if len(up) else 0) - 400)
    time = np.arange(len(lift)) * .002
    top, middle, low = axes[:, column]
    show = slice(first, None)
    top.plot(time[show], lift[show], color='#1f4e79', lw=1.8)
    top.axhline(10, color='#999999', ls=':', lw=1)
    begin = up[0] if len(up) else first
    middle.plot(time[begin:], np.linalg.norm(held[begin:] - held[begin], axis=1), color='#7a4b9d', lw=1.8)
    middle.axhline(2, color='#999999', ls=':', lw=1)
    low.plot(time[show], force[show, 0], color='#c55a11', lw=1, label='fixed jaw')
    low.plot(time[show], force[show, 1], color='#2e8b57', lw=1, label='moving jaw')
    gaps = (lift >= 10) & (listed == 0) & (force > 0).all(1)
    low.scatter(time[gaps], np.full(gaps.sum(), -.6), s=5, color='#cc0000', label='not in the contact list\nalthough both press', zorder=3)
    for axis in (top, middle, low):
        for value, colour, style in zip(verdicts.split(','), ('#000000', '#cc0000'), ('-', '--')):
            if value not in ('', '-'):
                axis.axvline(float(value), color=colour, ls=style, lw=1.3)
        if extra < len(lift):
            axis.axvspan(time[extra], time[-1], color='#f2e6c9', alpha=.6, lw=0)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(alpha=.25)
    top.set_title(label, fontsize=11)
    low.set_xlabel('seconds')
for axis, name in zip(axes[:, 0], ('height above its place, mm', 'slip in the hand, mm', 'jaw force, N')):
    axis.set_ylabel(name)
axes[2, 0].legend(fontsize=8, frameon=False, loc='upper left')
figure.suptitle(sys.argv[2], fontsize=12.5)
figure.tight_layout()
figure.savefig(Path(sys.argv[1]), dpi=110)
