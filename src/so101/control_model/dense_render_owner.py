"""One worker-local native scene. All pixels/labels are produced after admission."""
from copy import deepcopy
import os
import time
from pathlib import Path

import mitsuba as mi
import numpy as np

from so101.live_dense_photo import DEFAULT_LDRAW, PROFILES
from so101.wrist_renderer import SAMPLES
from .dense_render_request import Admission, digest, file_digest, stamp, topology
from .dense_wrist_provider import DenseProvider
from .live_amodal import LiveAmodal
from .seen_command import Errors
from .seen_scene import jaws_of


def free_goal(candidates, trajectory, frame):
    """The first of these places on the table that lies clear of all pieces and away from the told one, or None."""
    bodies, own = np.asarray(trajectory['body_poses_xyz_wxyz'][frame])[:, :2], trajectory.command['target_index']
    for goal in candidates:
        if np.linalg.norm(bodies - goal, axis=1).min() > .035 and .06 < np.linalg.norm(bodies[own] - goal) < .3:
            return [float(v) for v in goal]
    return None


def off_path_window(scene, trajectory, frame, seed):
    """Move the arm in ``scene`` beside its recorded path around ``frame``, if this window allows it."""
    from so101.off_path import HISTORY, HORIZON, robot_of, shift_window, shifted

    robot = robot_of(trajectory)
    shift, why = shift_window(trajectory, frame, seed, robot)
    if shift is not None:
        window = slice(frame - HISTORY + 1, frame + HORIZON + 1)
        links = np.array(trajectory['arm_poses_xyz_wxyz'])
        links[window] = [robot.arm_fk(q) for q in shifted(trajectory['joint_positions_rad'][window], shift)]
        scene._links = links
    return shift, why


class Owner:
    def __init__(self, catalog, renderer=None, validation=False):
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0' or not __debug__:
            raise RuntimeError('signed-v3 requires fallback disabled and renderer assertions enabled')
        self.admit = Admission(catalog, validation)
        self.p = DenseProvider(graph_reuse=True, simulated_command=True, signed_geometry=True, renderer=renderer)
        self.binding = self.static = None
        self.generation = 0
        self.label_key = None
        self.label_window = {}

    def _open(self, trajectory):
        scene = self.p.scene_type(trajectory, **self.p.renderer)
        if mi.variant() != 'metal_ad_rgb' or (scene._profile['samples'], scene._profile['seed']) != (self.p.renderer.get('samples', SAMPLES), 1108):
            raise RuntimeError('production renderer mismatch')
        return scene

    def bind(self, trajectory, pile, told_goal=None):
        """Point the scene at a recording. ``build`` means the pile's bodies were replaced, not that anything was compiled."""
        p = self.p
        root = Path(os.environ.get('SO101_LDRAW_SOURCE', DEFAULT_LDRAW))
        files = [root/'complete.zip', root/'ldraw/LDConfig.ldr', PROFILES/'dense_arm_visual_v1.npz', PROFILES/'pile_pathtrace_v1.json']
        resources = [file_digest(stamp(f)) for f in files]
        doc = trajectory.doc
        identity = (pile, str(trajectory.folder), doc['motion_sha256'], digest(trajectory.command), resources, *([tuple(told_goal)] if told_goal else []))
        if identity == self.binding:
            return 'resident'
        static = (pile, topology(trajectory.parts, trajectory.static_boxes, resources))
        if p.scene is None:
            p.scene = self._open(trajectory)
        else:
            p.scene.bind_trajectory(trajectory)
        if told_goal:  # The way to the piece is the same for a grasp and a place: this window is told as a place (coordinator, Dec 31). Any other window binds anew.
            p.scene.phrase, p.scene.goal = 'place', np.asarray([*told_goal, -.003])
        operation = 'rebind' if static == self.static else 'build'
        self.generation += operation == 'build'
        p.amodal = LiveAmodal(p.scene)
        self.static, self.binding, p.key = static, identity, doc['recording_sha256']
        return operation

    def __call__(self, request):
        start = time.monotonic()
        p = self.p
        p.guard()
        if 'catalog' in request and Path(request['catalog']) != self.admit.view.root:
            others = self.__dict__.setdefault('others', {})  # The continuous loop goes back and forth between the large set and small new ones (Dec 31).
            others[self.admit.view.root] = self.admit
            self.admit = others.pop(Path(request['catalog']), None) or Admission(request['catalog'])
        source, md, rows, trajectory = self.admit.check(request)
        begin_bind = time.monotonic()
        had_scene = self.static is not None
        goal = free_goal(request['told_place'], trajectory, rows[0]['source_frame']) if request.get('told_place') else None
        if goal:
            assert trajectory.command['phrase'] == 'grasp' and request.get('off_path_seed') is None and not request.get('reuse_label_window')
            for row in rows:
                row['command_roles'] = ['object', 'destination']
        op = self.bind(trajectory, request['pile_sha256'], goal)
        # Matt's table is open: this window without the walls. They only sink under the table, so the scene stays the same one and costs nothing.
        p.scene.static_boxes = [[[box[0][0], box[0][1], box[0][2] - 5.], *box[1:]] for box in trajectory.static_boxes] if request.get('open_table') else trajectory.static_boxes
        p.scene.renderer.shown = None
        bind_s = time.monotonic() - begin_bind
        p.current, p.images = source, []
        off_path = None
        if request.get('off_path_seed') is not None:
            if request.get('reuse_label_window'):
                raise ValueError('a shifted window shares no labels with its neighbours')
            shift, why = off_path_window(p.scene, trajectory, rows[0]['source_frame'], request['off_path_seed'])
            off_path = dict(reason=why) if shift is None else dict(joints=list(shift.joints), steps=shift.steps, hand=list(shift.hand))
        try:
            return self._render(request, source, md, rows, trajectory, off_path, start, begin_bind, had_scene, op, bind_s)
        finally:
            if off_path is not None:
                p.scene._links = trajectory['arm_poses_xyz_wxyz']  # The scene stays bound to the recording.

    def _render(self, request, source, md, rows, trajectory, off_path, start, begin_bind, had_scene, op, bind_s):
        p = self.p
        p.scene.audit_masks = request.get('audit_masks', False)
        p.begin_update()
        p.start(rows[0])
        label_begin = time.monotonic()
        reuse = request.get('reuse_label_window', False)
        if type(reuse) is not bool:
            raise ValueError('reuse_label_window must be boolean')
        # binding includes the recording, its motion SHA, the command (target and goal),
        # pile, rig/profile/LDraw digests. Never transfer rows across scene generations.
        scope = (self.binding,self.static,self.generation,str(source),md['recording_id'],md['frames_sha256'],
                 tuple(request['roles']),p.scene.audit_masks,
                 p.signed_geometry,p.partial_future_geometry,p.simulated_command)
        if not reuse or op != 'resident' or scope != self.label_key:
            self.label_window.clear()
        p._prepare_labels(source, md, rows, 0, 50, op=='build', had_scene and op=='build', bind_s if op=='build' else 0.,
                          previous_window=self.label_window if reuse else None)
        # Replace, do not accumulate. Store only labels from this admitted request;
        # outstanding IPC responses cannot mutate the next request's stored rows.
        if reuse:
            self.label_window = {(r['source_frame'],r['tick'],tuple(r['command_roles'])):deepcopy(r) for r in rows}
        self.label_key = scope if reuse else None
        spot = None
        if request.get('seen') is not None:  # The scene shows the arm where the picture does, shifted or not.
            command = p.describe(rows, 0, 50, jaws_of(trajectory), float(trajectory.joint_limits[5, 0]), seed=request['seen']['attempt'], errors=Errors(**request['seen']['errors']))
            if request.get('target_mask') and (shown := command.spot(rows[0]['source_frame'])) is not None:
                spot = np.packbits(shown).tobytes()
        p.last['sample_index'] = request['offset']
        rgb_begin = time.monotonic()
        rgb = p(source,rows[0])
        rgb_end = time.monotonic()
        accounting = p.finish_update(1)
        mask = np.packbits(p.scene.target_mask(rows[0]['source_frame'])).tobytes() if request.get('target_mask') else None  # Of the very pose that was shown, shifted or not.
        accounting.update(label_window_hits=p.last['cached_label_frames'],label_window_misses=p.last['label_calls'])
        if accounting['label_window_hits']+accounting['label_window_misses'] != 51:
            raise RuntimeError('invalid label-window accounting')
        return dict(rgb=rgb, **({'target_mask': mask} if mask is not None else {}), **({'goal_mask': spot} if spot is not None else {}), labels=rows, last=p.last, accounting=accounting, off_path=off_path,
                    telemetry=dict(pid=os.getpid(),begin=start,end=time.monotonic(),label_begin=label_begin,rgb_begin=rgb_begin,rgb_end=rgb_end,binding=op,bind_seconds=bind_s,
                                   pile_sha256=self.static[0], static_sha256=self.static[1],scene_generation=self.generation,
                                   command_sha256=self.binding[3],target=p.scene.target_index,part=p.scene.target_part,
                                   goal=None if p.scene.goal is None else p.scene.goal.tolist()))

    def close(self):
        self.p.close()
