"""Calibrate an LM-selected actual RGB-D pixel against its frozen destination.

This never selects a pixel, chooses a motor action, queries a private object pose,
advances dynamics or returns an action plan. The LM must inspect the image and
choose a fresh pixel and a separately bounded action after reading the result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from so101.rust_demonstrations import digest, write_new
from so101.rust_wrist_labels import project_world, unproject_pixel

SUPPORT_SCHEMA = 'lm-selected-rgbd-action-support-v3'


def validate_support(root, support_path, observed_frame, native_tick):
    """Fail closed before motor intent; v1/v2 remain historical under their original math."""
    root, support_path = root.resolve(), support_path.resolve()
    if not support_path.is_relative_to(root):
        raise ValueError('pixel support must be an immutable artifact inside this run')
    support = json.loads(support_path.read_text())
    required = {'schema', 'source_frame', 'native_tick', 'source_metadata_sha256',
                'source_wrist_sha256', 'depth_sha256', 'frozen_destination_command',
                'selected_visible_object_pixel_xy', 'sample_center_uv_px'}
    if required-set(support):
        raise ValueError('pixel support missing required full pins; regenerate NEW v3 support from fresh image')
    if support['schema'] != SUPPORT_SCHEMA:
        raise ValueError('legacy pixel support is historical only; regenerate NEW v3 support from fresh image')
    if support['source_frame'] != observed_frame or support['native_tick'] != native_tick:
        raise ValueError('pixel support does not match the freshly inspected state')
    metadata_path = root/f'{observed_frame}.json'
    if digest(metadata_path) != support['source_metadata_sha256']:
        raise ValueError('pixel support camera metadata hash changed')
    metadata = json.loads(metadata_path.read_text())
    if metadata['tick'] != native_tick:
        raise ValueError('pixel support camera metadata is not the current native tick')
    index = np.asarray(support['selected_visible_object_pixel_xy'])
    center = np.asarray(support['sample_center_uv_px'], dtype=float)
    if (index.shape != (2,) or not np.issubdtype(index.dtype, np.integer)
            or center.shape != (2,) or not np.array_equal(center, index+.5)
            or np.any(index < 0) or index[0] >= metadata['camera']['width']
            or index[1] >= metadata['camera']['height']):
        raise ValueError('pixel support must use integer indices and their actual pixel-center UV')
    for key, name, expected in (
        ('wrist', 'wrist image', support['source_wrist_sha256']),
        ('depth', 'depth', support['depth_sha256']),
    ):
        path = (root/metadata[key]).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError(f'pixel support {name} hash changed')
    if metadata['wrist_sha256'] != support['source_wrist_sha256']:
        raise ValueError('pixel support references a different wrist image')
    reference = support['frozen_destination_command']
    if not isinstance(reference, dict) or not {'path', 'sha256'} <= set(reference):
        raise ValueError('pixel support missing frozen destination full pins')
    command_path = Path(reference['path']).resolve()
    if not command_path.is_relative_to(root) or digest(command_path) != reference['sha256']:
        raise ValueError('pixel support frozen destination command hash changed')
    pending = [p.resolve() for p in root.glob('command-*/command.json')
               if not (p.parent/'qualification.json').exists()]
    if len(pending) != 1 or command_path != pending[0]:
        raise ValueError('pixel support must bind the one unambiguous CURRENT open command')
    return dict(path=str(support_path.relative_to(root)), sha256=digest(support_path), schema=SUPPORT_SCHEMA)


def pixel_support(root, observed_frame, selected_pixel_xy, command_folder, output):
    metadata_path = root/f'{observed_frame}.json'
    metadata = json.loads(metadata_path.read_text())
    command_path = command_folder/'command.json'
    command = json.loads(command_path.read_text())
    if digest(root/metadata['wrist']) != metadata['wrist_sha256']:
        raise ValueError('actual observed wrist image changed')
    pixel = np.asarray(selected_pixel_xy, dtype=int)
    width, height = metadata['camera']['width'], metadata['camera']['height']
    if pixel.shape != (2,) or np.any(pixel < 0) or pixel[0] >= width or pixel[1] >= height:
        raise ValueError('LM must select an actual valid pixel from inspected image')
    depth_path = root/metadata['depth']
    depth = np.load(depth_path)
    if depth.shape != (height, width):
        raise ValueError('actual camera/depth resolution mismatch')
    distance = float(depth[pixel[1], pixel[0]])
    if not np.isfinite(distance) or not .01 <= distance <= .4:
        raise ValueError('selected measured optical depth outside supported workspace')
    destination = command['destination_world_m']
    if destination is None:
        raise ValueError('command has no frozen LM-selected destination')
    # Depth[i,j] is measured along the raster ray through (j+.5,i+.5).
    # unproject_pixel consumes continuous UV and must not add another half pixel.
    sample_center = pixel.astype(float)+.5
    point = unproject_pixel(metadata['camera'], sample_center, distance)
    delta = np.asarray(destination)-point
    _, projected, optical_depth = project_world(metadata['camera'], destination)
    record = dict(schema=SUPPORT_SCHEMA,
        source_frame=observed_frame, native_tick=metadata['tick'], time_s=metadata['time_s'],
        source_metadata_sha256=digest(metadata_path), source_wrist_sha256=metadata['wrist_sha256'],
        depth_sha256=digest(depth_path), selected_visible_object_pixel_xy=pixel.tolist(),
        sample_center_uv_px=sample_center.tolist(),
        pixel_coordinate_convention='selected integer indices; raster centers index+0.5; continuous UV from top-left',
        selected_visible_object_pixel_depth_m=distance,
        frozen_destination_command=dict(path=str(command_path), sha256=digest(command_path)),
        destination_projected_uv_px=projected.tolist(), destination_optical_depth_m=float(optical_depth),
        destination_minus_selected_surface_world_m=delta.tolist(),
        method='actual LM-selected pixel/depth and public calibration, not native/private target pose',
        motor_action_chosen=False, dynamics_advanced=False, source_sha256=digest(Path(__file__)))
    write_new(output, record)
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--observed-frame', required=True)
    p.add_argument('--selected-pixel-xy', type=int, nargs=2, required=True,
                   help='zero-based raster indices; actual continuous sample center is index+0.5')
    p.add_argument('--command-folder', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(pixel_support(args.root, args.observed_frame, args.selected_pixel_xy,
        args.command_folder, args.output), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
