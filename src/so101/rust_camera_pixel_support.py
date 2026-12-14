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
    point = unproject_pixel(metadata['camera'], pixel, distance)
    delta = np.asarray(destination)-point
    _, projected, optical_depth = project_world(metadata['camera'], destination)
    record = dict(schema='lm-selected-rgbd-action-support-v1',
        source_frame=observed_frame, native_tick=metadata['tick'], time_s=metadata['time_s'],
        source_metadata_sha256=digest(metadata_path), source_wrist_sha256=metadata['wrist_sha256'],
        depth_sha256=digest(depth_path), selected_visible_object_pixel_xy=pixel.tolist(),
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
    p.add_argument('--selected-pixel-xy', type=int, nargs=2, required=True)
    p.add_argument('--command-folder', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(pixel_support(args.root, args.observed_frame, args.selected_pixel_xy,
        args.command_folder, args.output), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
