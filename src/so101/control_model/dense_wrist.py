"""Wrist-only RGB and pose-dependent entity supervision from recorded Rust states."""
import json
from pathlib import Path

import mitsuba as mi
import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model.dataset import oriented_box_from_mask
from so101.live_dense_photo import RecordedPhotoRenderer
from so101.dense_oriented_command import projected_disk_mask


class DenseWristScene(RecordedPhotoRenderer):
    wrist_only = True
    first_hit_labels = False  # Historical runs retain the full intersection.

    def __init__(self, path, *, variant='llvm_ad_rgb'):
        super().__init__(path, variant=variant)
        self.bind_command(json.loads((Path(path)/'frozen_command_source.json').read_text()))
        yy, xx = np.mgrid[:240, :320]
        self.pixel_centers = mi.Point2f((xx.ravel()+.5)/320, (yy.ravel()+.5)/240)

    def bind_command(self, frozen):
        if (frozen['target_index'], frozen['target_part']) != (self.target_index, self.target_part):
            raise ValueError('Frozen command target and recorded body differ')
        self.phrase = frozen['command']
        self.goal = None
        if self.phrase in ('push', 'place'):
            xy = frozen['goal_xy']
            if isinstance(xy,str):
                xy = xy.split(',')
            self.goal = np.asarray([float(xy[0]), float(xy[1]), -.003])
        elif self.phrase not in ('view','grasp'):
            raise ValueError('Unknown dense command')
        self.target_shape = next(s for s in self._sc.shapes() if s.id() == f'b{self.target_index}')

    def render_source(self):
        raise RuntimeError('No external RGB input in the entity controller')

    def wrist_labels(self, frame):
        self._frame(frame)
        sensor = self._sc.sensors()[0]
        rays, _ = sensor.sample_ray(0, .5, self.pixel_centers, mi.Point2f(.5))
        # Only the nearest instance ID and hit distance enter labels (dc80f8b4).
        hit = (self._sc.ray_intersect_preliminary(rays) if self.first_hit_labels
               else self._sc.ray_intersect(rays))
        masks = [np.asarray(hit.instance == self.target_shape).reshape(240,320)]
        centers = [self._bodies[frame,self.target_index,:3]]
        roles = ['object']
        if self.goal is not None:
            mask = projected_disk_mask(rays.o, rays.d, self.goal[:2], self.goal[2], .008 if self.phrase=='push' else .010, 240, 320)
            # Keep only rays unobstructed up to the declared ground-plane disk.
            with np.errstate(divide='ignore',invalid='ignore'):
                distance = (self.goal[2]-np.asarray(rays.o.z))/np.asarray(rays.d.z)
            mask_disk = mask
            masks.append(mask & (np.asarray(hit.t)+1e-4 >= distance).reshape(mask.shape))
            centers.append(self.goal); roles.append('destination')
        cam=self._rig['camera']; link=self._links[frame,cam['link']]; rot=Rotation.from_quat(np.roll(link[3:],-1)).as_matrix()
        origin=link[:3]+rot@cam['pos']; basis=rot@cam['rot']; half=np.tan(np.deg2rad(self._rig['wrist_fovy'])/2)
        boxes=[]; image_boxes=[]; visible=[]; depths=[]; known=[]
        for mask, center in zip(masks,centers):
            x,y,z=basis.T@(center-origin); depth=-z
            *box, vis=oriented_box_from_mask(mask)
            image_boxes.append(list(box))  # gold planner annotation from visible pixels only, never the projected private center
            valid=bool(vis and np.isfinite(depth) and depth>0)
            if valid:
                box[:2]=np.clip([.5+x/(2*depth*half*320/240), .5-y/(2*depth*half)],-4,5).tolist()
            boxes.append(box); visible.append(float(vis)); depths.append(float(depth) if valid else 0.); known.append(float(valid))
        audit = {}
        if getattr(self, 'audit_masks', False):
            import hashlib
            audit = {'visible_mask_sha256': [hashlib.sha256(np.packbits(m).tobytes()).hexdigest() for m in masks],
                     'visible_mask_pixels': [int(m.sum()) for m in masks]}
            if self.goal is not None:
                audit['projected_disk_pixels'] = int(mask_disk.sum())
        return {**audit,'visible_mask_command_boxes':image_boxes,'command_boxes':boxes,'command_visibility':visible,'command_depth_m':depths,'command_depth_valid':known,'command_center_valid':known,'command_roles':roles}
