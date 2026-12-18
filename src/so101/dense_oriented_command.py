"""Frozen public command boxes using the same oriented-mask encoding as the entity model."""
import math
import numpy as np
from so101.control_model.dataset import oriented_box_from_mask
from so101.control_model.command import BaseCommand, CommandEntity


def command_box(mask):
    cx, cy, mean, ax, ay, visible = oriented_box_from_mask(mask)
    if not visible:
        raise ValueError('no visible pixels for command box')
    delta = math.hypot(ax, ay)
    angle = (math.atan2(ay, ax) / 2 + math.pi / 2) % math.pi - math.pi / 2 if delta > 1e-14 else 0.
    box = (cx, cy, mean + delta, mean - delta, angle)
    entity = CommandEntity('visible', 'object', box)
    np.testing.assert_allclose(entity.box_features, [cx, cy, mean, ax, ay], rtol=0, atol=1e-7)
    return list(box)


def update_photo_command(cmd, target_mask, goal_mask=None):
    masks={'object':target_mask,'destination':goal_mask}
    for e in cmd['entities']:
        if masks[e['role']] is None: raise ValueError('missing source role geometry')
        e['box_cxcywhr']=command_box(masks[e['role']])
    BaseCommand.from_dict(cmd)
    return cmd


def command_context(cmd):
    entities={e.role:e for e in BaseCommand.from_dict(cmd).entities}
    binary=cmd['phrase'] in ('push','place')
    if binary != ('destination' in entities):raise ValueError('destination mismatch')
    return np.array([*entities['object'].box_features, *(entities['destination'].box_features if binary else (0.,)*5), 1., float(binary)],np.float32)


def projected_disk_mask(ray_origins, ray_dirs, goal_xy, table_z, radius, height, width):
    """Project the actual declared tolerance disk in the source camera, not an axis-aligned sprite."""
    o=np.asarray(ray_origins).reshape(3,-1).T; d=np.asarray(ray_dirs).reshape(3,-1).T
    with np.errstate(divide='ignore',invalid='ignore'):
        depth=(table_z-o[:,2])/d[:,2];xy=o[:,:2]+depth[:,None]*d[:,:2];inside=(depth>0)&((np.square(xy-np.asarray(goal_xy)).sum(axis=1))<=radius**2)
    return inside.reshape(height,width)
