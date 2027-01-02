"""Two questions on stored pictures, without playing: does the model still close where the planner closes, and does it still turn a hand that is nearly right? A guard for training that has no lessons in it.

The states are of piles that were never taught. Two draws of noise for each."""
import hashlib
import pickle
from pathlib import Path
import time

import numpy as np

CARRIED_OUT = 15  # Rows of a plan before the next one.
SHUT = -.1  # The jaw's angle from which it counts as closed.
TILTS = (0, 10), (10, 20), (20, 45)  # Degrees off vertical.


def first_closing(plans, last):
    """The first row of each plan ``[n, rows, 6]`` in which the jaws begin to close, .1 rad below the last order ``[n, 6]``; 99: never, -1: closed already."""
    shut = plans[:, :, 5] < last[:, None, 5] - .1
    first = np.where(shut.any(1), shut.argmax(1), 99)
    first[last[:, 5] < SHUT] = -1
    return first


class ClosingPanel:
    def __init__(self, folder, robot, normalization):
        """``folder``: rows.pkl with ``asked`` and images.npy. ``robot``: a robot_geometry."""
        folder = Path(folder)
        self.asked = pickle.loads((folder / 'rows.pkl').read_bytes())['asked']
        self.pictures = np.load(folder / 'images.npy', mmap_mode='r')
        self.robot, self.normalization = robot, normalization

    def _waits(self, plans, last, first):
        """Next to nothing happens in the rows carried out, so that the next picture is the same again."""
        begin, end = (np.array([self.robot.hand(q) for q in some]) * 1000 for some in (last, plans[:, CARRIED_OUT - 1]))
        way, drop, turn = np.linalg.norm(end - begin, axis=1), begin[:, 2] - end[:, 2], np.degrees(np.abs(plans[:, CARRIED_OUT - 1, 4] - last[:, 4]))
        return (first >= CARRIED_OUT) & (drop < 6) & (way < 4) & (turn < 3)

    def _tilt(self, joints):
        along = self.robot.site_offset / np.linalg.norm(self.robot.site_offset)
        return float(np.degrees(np.arccos(np.clip(-(self.robot.frames(joints)[4][1] @ along)[2], -1, 1))))

    def _plans(self, rows, decide):
        from so101.trajectory_data import decode_actions, decode_joints

        s, plans = self.normalization, []
        for low in range(0, len(rows), 16):
            some = rows[low:low + 16]
            samples = [dict(r['sample'], images=np.array(self.pictures[r['number']]), actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool),
                            entity_camera_position=np.zeros((4, 3), np.float32), task='grasp') for r in some]
            draws = []
            for draw in range(2):
                chunks = decide(samples, [int(hashlib.sha256(f"{r['id']}/{r.get('tick', r['first'])}/{draw}".encode()).hexdigest()[:7], 16) for r in some])[0]
                last = [(np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32) for r in some]
                draws.append([decode_joints(decode_actions(np.asarray(c, np.float32), own, s), r['limits']) for r, c, own in zip(some, chunks, last, strict=True)])
            plans += list(zip(*draws))
        return np.array(plans)  # [state, draw, row, joint]

    def __call__(self, decide):
        """``decide(samples, seeds)`` as BatchPolicy's."""
        began, out, share = time.time(), {}, lambda values: round(float(np.mean(values)), 3)
        for name, rows in self.asked.items():
            plans, last = self._plans(rows, decide), np.array([r['applied'] for r in rows])
            if name == 'single':
                first = [first_closing(plans[:, d], last) for d in range(2)]
                soon, waits = np.mean([(f >= 0) & (f < CARRIED_OUT) for f in first], 0), np.mean([self._waits(plans[:, d], last, first[d]) for d in range(2)], 0)
                planner = np.array([r['first'] for r in rows])
                closes, still = (planner >= 0) & (planner < CARRIED_OUT), planner >= 30
                lean = np.array([self._tilt(r['wanted'][min(max(r['first'], 0), 49)]) for r in rows])
                out['on_time_by_tilt'] = {f'{low}-{high}': [share(soon[own]) if own.any() else None, int(own.sum())] for low, high in TILTS for own in [closes & (lean >= low) & (lean < high)]}
                out.update(closes_on_time=share(soon[closes]), of=int(closes.sum()), closes_too_early=share(soon[still]), waits_where_the_planner_closes=share(waits[closes]), waits_elsewhere=share(waits[still]))
            else:
                theirs, turn = np.degrees([r['wanted'][-1, 4] - r['applied'][4] for r in rows]), np.degrees(plans[:, :, -1, 4] - last[:, None, 4]).mean(1)
                near = np.array([bool(r['middling']) for r in rows])
                out.update(turn_share=round(float(np.dot(turn[near], theirs[near]) / np.dot(theirs[near], theirs[near])), 3), turns_right_way=share(turn[near] * theirs[near] > 0), hardly_turns=share(np.abs(turn[near]) < 2),
                           turns_of=int(near.sum()), right_hands_turned_over_5=share(np.abs(turn[~near]) > 5))
        return dict(out, took_s=round(time.time() - began, 1))
