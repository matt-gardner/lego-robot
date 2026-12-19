"""One worker-local native scene. All pixels/labels are produced after admission."""
from copy import deepcopy
import json
import os
import time
from pathlib import Path

import mitsuba as mi
import numpy as np

from so101.live_dense_photo import DEFAULT_LDRAW, PROFILES
from .dense_render_request import Admission, digest, file_digest, local, stamp, topology
from .dense_wrist_provider import DenseProvider
from .live_amodal import LiveAmodal


def relocate_rim(scene, rim):
    """Stock cube bakes its transform into positions/normals at construction.

    Use identical plugin-generated buffers; never retain a second scene, alter
    materials/instances or approximate transformed flat normals ourselves.
    """
    from scipy.spatial.transform import Rotation
    from so101.live_dense_photo import _transform
    for i, rb in enumerate(rim):
        rot = Rotation.from_quat(np.roll(rb[2] if len(rb)>2 else [1,0,0,0],-1)).as_matrix()
        cube = mi.load_dict({'type':'cube','to_world':_transform(rot,rb[0]) @ mi.ScalarTransform4f.scale(rb[1])})
        pars = mi.traverse(cube)
        for field in ('vertex_positions','vertex_normals'):
            scene._pars[f'rim{i}.{field}'] = pars[field]
    scene._pars.update()


class Owner:
    def __init__(self, catalog):
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0' or not __debug__:
            raise RuntimeError('signed-v3 requires fallback disabled and renderer assertions enabled')
        self.admit = Admission(catalog)
        self.p = DenseProvider(first_hit_labels=True, graph_reuse=True, simulated_command=True, signed_geometry=True)
        setting=os.environ.get('SO101_DENSE_SCENE_LOCAL_MATERIALS','0')
        if setting not in ('0','1'):
            raise ValueError('SO101_DENSE_SCENE_LOCAL_MATERIALS must be 0 or 1')
        if setting=='1':
            from so101.experimental_wrist_replay import SharedMaterialReplayWristScene
            self.p.scene_type=SharedMaterialReplayWristScene
        self.binding = self.static = None
        self.generation = 0
        self.label_key = None
        self.label_window = {}

    def _open(self, raw):
        scene = self.p.scene_type.open(raw, variant='metal_ad_rgb')
        if mi.variant() != 'metal_ad_rgb' or (scene._profile['samples'],scene._profile['seed']) != (1024,1108):
            raise RuntimeError('production renderer mismatch')
        return scene

    def bind(self, md, pile):
        p = self.p
        raw = local(md['dense_recording'])
        frozen = json.loads((raw/'frozen_command_source.json').read_text())
        npz = raw/'episode.npz'
        root = Path(os.environ.get('SO101_LDRAW_SOURCE', DEFAULT_LDRAW))
        files = [root/'complete.zip', root/'ldraw/LDConfig.ldr', PROFILES/'dense_arm_visual_v1.npz', PROFILES/'pile_pathtrace_v1.json']
        resources = [file_digest(stamp(f)) for f in files]
        key = md['recording_sha256']
        if file_digest(stamp(npz)) != key:
            raise ValueError('recording SHA mismatch')
        identity = (pile, str(raw), key, digest(frozen), resources)
        if identity == self.binding:
            return 'resident'
        with np.load(npz, allow_pickle=False) as pack:
            parts, signature = topology(pack, resources)
            target = int(pack['target'])
            if not (0 <= target < len(parts) and target == frozen['target_index'] == md['target'] and
                    parts[target]['part_id'] == frozen['target_part'] and frozen['command'] == md['task'] and frozen['source_tick'] == 0):
                raise ValueError('frozen command and recording disagree')
            if frozen['command'] in ('push', 'place'):
                xy = frozen['goal_xy']
                xy = np.asarray(xy.split(',') if isinstance(xy,str) else xy, dtype=float)
                if xy.shape != (2,) or not np.isfinite(xy).all():
                    raise ValueError('invalid goal XY')
            rim = json.loads(pack['rim'].item())
            static = (pile, signature)
            if static != self.static:
                p.close()
                p.scene = self._open(raw)
                p.scene.first_hit_labels = True
                self.generation += 1
                operation = 'build'
            else:
                scene = p.scene
                bodies, links = pack['bodies'], pack['links']
                if (bodies.shape[1:] != scene._bodies.shape[1:] or links.shape[1:] != scene._links.shape[1:] or len(bodies) != len(links)):
                    raise ValueError('pose topology mismatch')
                scene._bodies, scene._links = bodies, links
                scene.num_observations = len(links)
                if self.rim != rim:
                    relocate_rim(scene, rim)
                scene._index = None  # force every transform dirty even on same-numbered frame
                scene.target_index, scene.target_part = target, parts[target]['part_id']
                scene.bind_command(frozen)
                operation = 'rebind'
        self.rim = rim
        p.amodal = LiveAmodal(raw,p.scene)
        self.static, self.binding, p.key = static, identity, key
        return operation

    def __call__(self, request):
        start = time.monotonic()
        p = self.p
        p.guard()
        source, md, rows = self.admit.check(request)
        begin_bind = time.monotonic()
        had_scene = self.static is not None
        op = self.bind(md,request['pile_sha256'])
        bind_s = time.monotonic() - begin_bind
        p.current, p.images = source, []
        p.scene.audit_masks = request.get('audit_masks', False)
        p.begin_update()
        label_begin = time.monotonic()
        reuse = request.get('reuse_label_window', False)
        if type(reuse) is not bool:
            raise ValueError('reuse_label_window must be boolean')
        # binding includes raw path, pose archive SHA, frozen command (target and goal),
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
                                   scene_local_materials=bool(getattr(p.scene,'scene_local_materials',False)),
                                   pile_sha256=self.static[0], static_sha256=self.static[1],scene_generation=self.generation,
                                   frozen_command_sha256=self.binding[3],target=p.scene.target_index,part=p.scene.target_part,
                                   goal=None if p.scene.goal is None else p.scene.goal.tolist()))

    def close(self):
        self.p.close()
