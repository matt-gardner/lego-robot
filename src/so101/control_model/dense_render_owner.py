"""One worker-local native scene. All pixels/labels are produced after admission."""
from copy import deepcopy
import os
import time
from pathlib import Path

import mitsuba as mi
import numpy as np
from scipy.spatial.transform import Rotation

from so101.live_dense_photo import DEFAULT_LDRAW, PROFILES, _transform
from .dense_render_request import Admission, digest, file_digest, stamp, topology
from .dense_wrist_provider import DenseProvider
from .live_amodal import LiveAmodal


def relocate_rim(scene, rim):
    """Stock cube bakes its transform into positions/normals at construction.

    Use identical plugin-generated buffers; never retain a second scene, alter
    materials/instances or approximate transformed flat normals ourselves.
    """
    for i, rb in enumerate(rim):
        rot = Rotation.from_quat(np.roll(rb[2] if len(rb) > 2 else [1, 0, 0, 0], -1)).as_matrix()
        cube = mi.load_dict({'type': 'cube', 'to_world': _transform(rot, rb[0]) @ mi.ScalarTransform4f.scale(rb[1])})
        pars = mi.traverse(cube)
        for field in ('vertex_positions', 'vertex_normals'):
            scene._pars[f'rim{i}.{field}'] = pars[field]
    scene._pars.update()


class Owner:
    def __init__(self, catalog):
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0' or not __debug__:
            raise RuntimeError('signed-v3 requires fallback disabled and renderer assertions enabled')
        self.admit = Admission(catalog)
        self.p = DenseProvider(first_hit_labels=True, graph_reuse=True, simulated_command=True, signed_geometry=True)
        self.binding = self.static = None
        self.generation = 0
        self.label_key = None
        self.label_window = {}

    def _open(self, trajectory):
        scene = self.p.scene_type(trajectory, variant='metal_ad_rgb')
        if mi.variant() != 'metal_ad_rgb' or (scene._profile['samples'], scene._profile['seed']) != (1024, 1108):
            raise RuntimeError('production renderer mismatch')
        return scene

    def bind(self, trajectory, pile):
        """Point the resident scene at a recording; rebuild only when its static geometry differs."""
        p = self.p
        root = Path(os.environ.get('SO101_LDRAW_SOURCE', DEFAULT_LDRAW))
        files = [root/'complete.zip', root/'ldraw/LDConfig.ldr', PROFILES/'dense_arm_visual_v1.npz', PROFILES/'pile_pathtrace_v1.json']
        resources = [file_digest(stamp(f)) for f in files]
        doc = trajectory.doc
        identity = (pile, str(trajectory.folder), doc['motion_sha256'], digest(doc['command']), resources)
        if identity == self.binding:
            return 'resident'
        static = (pile, topology(trajectory.parts, trajectory.static_boxes, resources))
        if static != self.static:
            p.close()
            p.scene = self._open(trajectory)
            p.scene.first_hit_labels = True
            self.generation += 1
            operation = 'build'
        else:
            rim = p.scene.static_boxes
            p.scene.bind_trajectory(trajectory)
            if rim != trajectory.static_boxes:
                relocate_rim(p.scene, trajectory.static_boxes)
            operation = 'rebind'
        p.amodal = LiveAmodal(p.scene)
        self.static, self.binding, p.key = static, identity, doc['recording_sha256']
        return operation

    def __call__(self, request):
        start = time.monotonic()
        p = self.p
        p.guard()
        source, md, rows, trajectory = self.admit.check(request)
        begin_bind = time.monotonic()
        had_scene = self.static is not None
        op = self.bind(trajectory, request['pile_sha256'])
        bind_s = time.monotonic() - begin_bind
        p.current, p.images = source, []
        p.scene.audit_masks = request.get('audit_masks', False)
        p.begin_update()
        label_begin = time.monotonic()
        reuse = request.get('reuse_label_window', False)
        if type(reuse) is not bool:
            raise ValueError('reuse_label_window must be boolean')
        # binding includes the recording, its motion SHA, the command (target and goal),
        # pile, rig/profile/LDraw digests. Never transfer rows across scene generations.
        scope = (self.binding,self.static,self.generation,str(source),md['recording_id'],md['frames_sha256'],
                 tuple(request['roles']),p.scene.audit_masks,p.scene.first_hit_labels,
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
        p.last['sample_index'] = request['offset']
        rgb_begin = time.monotonic()
        rgb = p(source,rows[0])
        rgb_end = time.monotonic()
        accounting = p.finish_update(1)
        accounting.update(label_window_hits=p.last['cached_label_frames'],label_window_misses=p.last['label_calls'])
        if accounting['label_window_hits']+accounting['label_window_misses'] != 51:
            raise RuntimeError('invalid label-window accounting')
        return dict(rgb=rgb, labels=rows, last=p.last, accounting=accounting,
                    telemetry=dict(pid=os.getpid(),begin=start,end=time.monotonic(),label_begin=label_begin,rgb_begin=rgb_begin,rgb_end=rgb_end,binding=op,bind_seconds=bind_s,
                                   pile_sha256=self.static[0], static_sha256=self.static[1],scene_generation=self.generation,
                                   command_sha256=self.binding[3],target=p.scene.target_index,part=p.scene.target_part,
                                   goal=None if p.scene.goal is None else p.scene.goal.tolist()))

    def close(self):
        self.p.close()
