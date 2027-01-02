"""Wrist-only RGB and pose-dependent entity supervision from recorded Rust states.

``LiveWristScene`` is what training uses. ``DenseWristScene`` builds one stock
scene per recording; it is slow and kept as the reference the live renderer is
compared against.
"""
import hashlib
import time

import mitsuba as mi
import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model.dataset import oriented_box_from_mask
from so101.live_dense_photo import RecordedPhotoRenderer
from so101.dense_oriented_command import projected_disk_mask
from so101.wrist_renderer import wrist_renderer


class DenseWristScene(RecordedPhotoRenderer):
    first_hit_labels = False

    def __init__(self, trajectory, *, variant='llvm_ad_rgb'):
        super().__init__(trajectory, variant=variant)
        self._bind_command(trajectory.command)
        yy, xx = np.mgrid[:240, :320]
        self.pixel_centers = mi.Point2f((xx.ravel()+.5)/320, (yy.ravel()+.5)/240)

    def bind_trajectory(self, trajectory):
        super().bind_trajectory(trajectory)
        self._bind_command(trajectory.command)

    def _bind_command(self, command):
        self.phrase = command['phrase']
        self.goal = None
        if self.phrase in ('push', 'place'):
            self.goal = np.asarray([*command['goal_xy'], -.003])
        elif self.phrase not in ('view','grasp'):
            raise ValueError('Unknown dense command')
        self.target_shape = next(s for s in self._sc.shapes() if s.id() == f'b{self.target_index}')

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
            audit = {'visible_mask_sha256': [hashlib.sha256(np.packbits(m).tobytes()).hexdigest() for m in masks],
                     'visible_mask_pixels': [int(m.sum()) for m in masks]}
            if self.goal is not None:
                audit['projected_disk_pixels'] = int(mask_disk.sum())
        return {**audit,'visible_mask_command_boxes':image_boxes,'command_boxes':boxes,'command_visibility':visible,'command_depth_m':depths,'command_depth_valid':known,'command_center_valid':known,'command_roles':roles}


class LiveWristScene:
    """One recording shown by the process-wide renderer. Creating one builds nothing that is specific to the recording."""

    def __init__(self, trajectory, **options):
        self.renderer = wrist_renderer(**options)
        self._profile, self._rig = self.renderer.profile, self.renderer.rig
        self.library = self.renderer.library
        self.audit_masks = False
        self.bind_trajectory(trajectory)

    @property
    def trace_graph(self):
        return self.renderer.trace_graph

    def bind_trajectory(self, trajectory):
        command = trajectory.command
        self.phrase = command['phrase']
        if self.phrase not in ('view', 'grasp', 'push', 'place'):
            raise ValueError('Unknown dense command')
        self.goal = np.asarray([*command['goal_xy'], -.003]) if self.phrase in ('push', 'place') else None
        self.parts, self.static_boxes = trajectory.parts, trajectory.static_boxes
        self.target_index, self.target_part = command['target_index'], trajectory.target_part
        self._bodies, self._links = trajectory['body_poses_xyz_wxyz'], trajectory['arm_poses_xyz_wxyz']
        self._started = None
        self._pile = trajectory.doc['pile_sha256']
        self.renderer.shown = None
        self._show()

    def _show(self):
        """Another scene in this process may have used the renderer since."""
        if self.renderer.shown is not self:
            self.renderer.set_pile(self._pile, self.parts, self.static_boxes)
            self.renderer.shown = self

    def start_wrist(self, frame):
        """Let the GPU trace this frame while the CPU prepares its labels."""
        self._show()
        self.renderer.pose(self._bodies[frame], self._links[frame])
        self._started = frame, self.renderer.trace(self._profile['seed'] + frame)

    def render_wrist(self, frame):
        """The image of this frame. Very rarely (once in 4,000 frames so far) a trace shows only the empty background; it is repeated."""
        for _ in range(3):
            if self._started is None or self._started[0] != frame:
                self.start_wrist(frame)
            pixels, self._started = self._started[1], None
            image = self.renderer.image(pixels)
            # From inside a piece the camera sees plain black, which is right; the empty background is grey.
            if np.ptp(image, axis=(0, 1)).max() > 2 or image.max() < 60:
                return image
            print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} blank_wrist_image frame {frame} of pile {self._pile[:12]}, target {self.target_index}; tracing it again', flush=True)
        raise RuntimeError(f'the wrist image of frame {frame} stays blank')

    def target_mask(self, frame):
        """Which pixels of this frame's picture show the told piece itself, ``[240, 320]``: nothing stands in front of it there. Empty if it is not in view."""
        self._show()
        return self.renderer.visible(self._bodies[[frame]], self._links[[frame]], self.target_index)[0][0][0]

    def wrist_label_window(self, frames):
        """Visibility and depth of the target and destination at each frame, from one batch of rays."""
        frames = np.asarray(frames)
        if frames.min() < 0 or frames.max() >= len(self._links):
            raise IndexError(frames)
        self._show()
        bodies, links = self._bodies[frames], self._links[frames]
        roles, centers, disk = ['object'], [bodies[:, self.target_index, :3]], None
        if self.goal is not None:
            roles.append('destination')
            centers.append(np.broadcast_to(self.goal, (len(frames), 3)))
            disk = (*self.goal, .008 if self.phrase == 'push' else .010)
        if self.audit_masks:
            masks, covered = self.renderer.visible(bodies, links, self.target_index, disk)
            seen = np.stack([m.any(axis=(1, 2)) for m in masks], 1)
        else:
            seen = self.renderer.seen(bodies, links, self.target_index, disk)
        origin, basis = self.renderer.camera(links)
        depth = np.stack([-((c - origin) * basis[:, :, 2]).sum(1) for c in centers], 1)
        known = seen & np.isfinite(depth) & (depth > 0)
        rows = []
        for i in range(len(frames)):
            row = dict(command_visibility=seen[i].astype(float).tolist(), command_depth_m=np.where(known[i], depth[i], 0.).tolist(),
                       command_depth_valid=known[i].astype(float).tolist(), command_center_valid=known[i].astype(float).tolist(), command_roles=list(roles))
            if self.audit_masks:
                row.update(visible_mask_sha256=[hashlib.sha256(np.packbits(m[i]).tobytes()).hexdigest() for m in masks],
                           visible_mask_pixels=[int(m[i].sum()) for m in masks])
                if covered is not None:
                    row['projected_disk_pixels'] = int(covered[i].sum())
            rows.append(row)
        return rows
