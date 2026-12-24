"""The learner's side of serve_episodes.py. Needs numpy only.

Everything goes through one folder that both sides see. Each slot has its own numbered messages, so no slot waits for
another. A request names the episode it is for and may bring the episode to continue with, so that a slot whose
episode ends answers with the first observation of the next one.
"""
from pathlib import Path
import re

from so101.exchange import receive, send

NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,99}')


class EpisodeClient:
    def __init__(self, folder):
        self.folder, self.waiting, self.number, self.changes = Path(folder), {}, {}, 0

    def hello(self, timeout=600.):
        """What the server says about itself: ``slots``, ``mode`` and ``engine``."""
        return receive(self.folder, 'ready', timeout)[0]

    def add(self, start, trajectory, late, limit_s=None, lead_limit_deg=None):
        """Prepare a start named ``start``: a recording, ``pile/traj``, and a ``late`` moment as in ``PolicyTrial``. ``prepared`` tells when it is usable.

        ``lead_limit_deg``: how far the applied target of each arm joint may be ahead of the measured one, see ``PreparedStart``."""
        self._change(dict(add=_name(start), trajectory=trajectory, late=late, limit_s=limit_s, **({} if lead_limit_deg is None else dict(lead_limit_deg=list(lead_limit_deg)))))

    def drop(self, start):
        """Forget a start. Episodes already running from it go on."""
        self._change(dict(drop=_name(start)))

    def finish(self):
        self._change(dict(finish=True))

    def _change(self, info):
        send(self.folder, f'change-{self.changes:08d}', info)
        self.changes += 1

    def prepared(self):
        """Answers to ``add`` since the last call: ``start``, and either ``ready`` with facts about it or ``refused`` with the reason."""
        return [receive(self.folder, path.stem)[0] for path in sorted(self.folder.glob('start-*.npz'))]

    def begin(self, slot, episode, start, keep_motion=False):
        """Start an episode in an idle slot."""
        self._ask(slot, dict(next=_next(episode, start, keep_motion)))

    def act(self, slot, episode, targets, then=None):
        """Run ``targets``, one row per camera frame of which the first is for now, so n + 1 rows run n frames.

        ``then``, an ``(episode, start)`` or ``(episode, start, keep_motion)``, is begun if this episode ends on the way.
        """
        self._ask(slot, dict(episode=episode, next=_next(*then) if then else None), targets=targets)

    def abandon(self, slot, episode, then=None):
        self._ask(slot, dict(episode=episode, abandon=True, next=_next(*then) if then else None))

    def _ask(self, slot, info, **arrays):
        if slot in self.waiting:
            raise RuntimeError(f'slot {slot} has not answered yet')
        number = self.number[slot] = self.number.get(slot, -1) + 1
        self.waiting[slot] = number
        send(self.folder, f'act-{slot}-{number}', info, **arrays)

    def answers(self):
        """``(slot, info, arrays)`` of every slot that has answered.

        ``info['ended']`` is the outcome of the episode that ended, if one did; ``info['episode']`` the one now running, if
        any, which the arrays describe. Arrays named ``final_...`` show the ended one's last moment.
        """
        found = []
        for slot, number in list(self.waiting.items()):
            if (self.folder / f'seen-{slot}-{number}.npz').exists():
                found.append((slot, *receive(self.folder, f'seen-{slot}-{number}')))
                del self.waiting[slot]
        if not found and (self.folder / 'STOPPED').exists():
            raise RuntimeError('the server has ended: ' + (self.folder / 'STOPPED').read_text())
        return found


def _name(text):
    if not NAME.fullmatch(str(text)):
        raise ValueError(f'{text!r} cannot be used in a file name')
    return str(text)


def _next(episode, start, keep_motion=False):
    return dict(episode=_name(episode), start=_name(start), keep_motion=bool(keep_motion))
