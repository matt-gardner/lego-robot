"""The scene's side of ``seen_command``: the masks it needs, and the jaws' angles of a recording or a running episode."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model.seen_command import FOCAL, HEIGHT, IN_FRONT, IN_HAND, JAW, LABEL_FRAMES, SPOT, WIDTH, Belief, Errors, camera_frame, command_numbers, middle_of, true_numbers


@lru_cache(maxsize=1)
def wrist_rig():
    """How the wrist camera sits on its link, from the renderer's own profile, without a renderer."""
    return json.loads(np.load(Path(__file__).resolve().parents[1] / 'renderer_profiles/dense_arm_visual_v1.npz')['meta'].item())['camera']


def jaws_of(trajectory):
    """Measured and commanded angle of the jaws at every observation of a recording. Before the first command they are told what they are."""
    ticks, measured = trajectory.observation_ticks, np.asarray(trajectory['joint_positions_rad'])[:, JAW]
    told = np.asarray(trajectory['applied_joint_targets_rad'])[np.maximum(ticks, 1) - 1, JAW]
    return measured, np.where(ticks > 0, told, measured)


def believe(belief, bodies, links, rig, measured, told):
    """Lead ``belief`` through these observations: ``[N, 7]`` poses of the piece and of the camera's link."""
    turns = Rotation.from_quat(np.roll(links[:, 3:], -1, axis=1)).as_matrix()
    hands = links[:, :3] + turns @ (np.asarray(rig['pos'], float) + (np.asarray(rig['rot'], float) * [1., -1., -1.]) @ IN_HAND)
    for piece, hand, jaw, order in zip(bodies, hands, measured, told, strict=True):
        belief.step(piece, hand, float(jaw), float(order))
    return belief


class SeenCommand:
    """The told piece and goal of one bound scene, as ``seen_command`` describes them."""

    def __init__(self, scene, middle, closed):
        """``middle``: of the piece's shape in its own frame. ``closed``: the jaws' angle when shut."""
        self.scene, self.middle, self.closed = scene, np.asarray(middle, float), closed
        self.rig, self.radius = scene._rig['camera'], SPOT.get(scene.phrase)

    def pixels(self, body, frame):
        return self.scene.renderer.visible(self.scene._bodies[[frame]], self.scene._links[[frame]], body)[0][0][0]

    def beside(self, frame):
        """The other piece in the picture that is nearest to the told one, or None."""
        bodies, own = self.scene._bodies[frame], self.scene.target_index
        origin, axes = camera_frame(self.scene._links[frame, self.rig['link']], self.rig)
        seen = (bodies[:, :3] - origin) @ axes
        with np.errstate(divide='ignore', invalid='ignore'):
            x, y = seen[:, 0] / seen[:, 2] * FOCAL, seen[:, 1] / seen[:, 2] * FOCAL
        there = (seen[:, 2] > IN_FRONT) & (np.abs(x) < WIDTH / 2) & (np.abs(y) < HEIGHT / 2)
        there[own] = False
        if not there.any():
            return None
        far = np.where(there, np.linalg.norm(bodies[:, :3] - bodies[own, :3], axis=1), np.inf)
        return int(far.argmin())

    def belief(self, frame, jaws, errors):
        """What the robot knows after every observation up to ``frame``."""
        link, own = self.rig['link'], self.scene.target_index
        upto = slice(frame + 1)
        return believe(Belief(self.closed, errors), self.scene._bodies[upto, own], self.scene._links[upto, link], self.rig, jaws[0][upto], jaws[1][upto])

    def now(self, frame, belief, seed, errors=Errors(), at=None):
        """The policy's numbers at ``frame``. ``at``: the attempt's own count of frames, where the scene holds only the newest."""
        scene = self.scene

        def neighbour(age):
            other = self.beside(max(frame - age, 0))
            return None if other is None else self.pixels(other, max(frame - age, 0))
        return command_numbers(frame if at is None else at, scene._links[frame, self.rig['link']], self.rig, belief, self.middle, scene.goal, self.radius,
                               pixels=lambda age: self.pixels(scene.target_index, max(frame - age, 0)), neighbour=neighbour, errors=errors, seed=seed)

    def later(self, frames, least=Errors.least_px):
        """The truth at later ``frames``, for training: numbers and which boxes are known."""
        scene, own, frames = self.scene, self.scene.target_index, np.asarray(frames)
        known = [i for i in LABEL_FRAMES if i < len(frames)]
        masks = scene.renderer.visible(scene._bodies[frames[known]], scene._links[frames[known]], own)[0][0]
        middles = np.array([middle_of(scene._bodies[f, own], self.middle) for f in frames])
        return true_numbers(scene._links[frames, self.rig['link']], self.rig, middles, scene.goal, self.radius, masks, known, least)

    def spot(self, frame):
        """The goal's visible pixels at ``frame``, or None without a goal."""
        scene = self.scene
        if scene.goal is None:
            return None
        return scene.renderer.visible(scene._bodies[[frame]], scene._links[[frame]], scene.target_index, (*scene.goal, self.radius))[0][1][0]

