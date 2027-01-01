"""The same state, asked about another piece.

Where the arm and the pile are does not depend on which piece the arm was told to grasp. Only what is measured and
judged does, so a kept episode can go on for any other piece.
"""
import math

import numpy as np

from so101 import arm_planner as planner

APART, ANGLE = .030, math.cos(math.radians(4))  # Metres between the centres of the pieces asked about from one state, and the cosine of the angle between them seen from the camera.


def retarget(trial, target):
    """Let an episode that stands somewhere go on for the piece ``target`` instead of its own. Returns it."""
    demo = trial.demo
    demo.target = demo.recorder.target = int(target)
    demo.cloud = planner.surface_points(demo.scene.parts[target])
    demo.start = demo.pose
    demo.recorder.touched_target, demo.recorder.touching, demo.recorder.lay = 0, set(), None
    trial.first, trial.most_lift = demo.centre(), 0.
    return trial


def in_reach(centre):
    """Whether a piece lies where recordings have their targets, seen from the arm's base."""
    radius, azimuth = np.hypot(*centre[:2]), np.arctan2(centre[1], centre[0])
    return bool(planner.REACH[0] <= radius <= planner.REACH[1] and abs(azimuth) <= planner.AZIMUTH)


def directions(camera, centres):
    """Unit rays from the camera to each piece, which is how a policy is told where its target is."""
    rays = np.asarray(centres, float) - np.asarray(camera, float)[:3]
    return rays / np.linalg.norm(rays, axis=1)[:, None]


def others_to_ask(centres, rays, pixels, own, taken, rng, most_unseen=1):
    """Yield other pieces, those in the wrist image first and otherwise in random order, each clearly apart from ``own`` and all in ``taken``.

    The caller extends ``taken`` by those that worked. At most ``most_unseen`` of them are not in the image: where such a
    piece lies can be told from its box, but not checked against the picture.
    """
    order = sorted(rng.permutation(len(centres)), key=lambda i: not pixels[i])
    for i in order:
        if not pixels[i] and sum(not pixels[j] for j in taken) >= most_unseen:
            return
        if i != own and in_reach(centres[i]) and all(np.linalg.norm(centres[i][:2] - centres[j][:2]) >= APART and rays[i] @ rays[j] <= ANGLE for j in (own, *taken)):
            yield int(i)
