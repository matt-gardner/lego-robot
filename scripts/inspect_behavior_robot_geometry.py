"""Read-only full-quality camera review of actual robot collision geometry.

Only ROBOT visibility differs from the original raster review; the object/table
remain unchanged. This calibration image is not photoreal training RGB, an object
pose oracle, or a dynamics/controller action.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj

from so101.robot_table_clearance import robot_body_ids, robot_table_clearance
from so101.rust_camera_teacher import NATIVE_SHA, _png
from so101.rust_behavior_collection import events, load
from so101.rust_demonstrations import capture_state, digest, runtime_identity, write_new
from so101.rust_wrist_labels import apply_state


def main():
    from legophys import World

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--frame-id', required=True)
    args = p.parse_args()
    root = args.root
    scene = load(root/'scene.json')
    if runtime_identity()['native_sha256'] != NATIVE_SHA:
        raise ValueError('requires exact original04 native source snapshot build')
    completed = [e for e in events(root) if 'snapshot' in e]
    source = completed[-1] if completed else scene['initial_snapshot']
    snapshot = root/source.get('snapshot', source.get('path', ''))
    expected = source.get('snapshot_sha256', source.get('sha256'))
    if digest(snapshot) != expected or digest(Path(scene['scene_xml_path'])) != scene['scene_xml_sha256']:
        raise ValueError('immutable scene/snapshot changed')
    world = World.restore(snapshot.read_bytes())
    before_state = capture_state(world)
    model = mj.MjModel.from_xml_path(scene['scene_xml_path'])
    data = mj.MjData(model)
    apply_state(model, data, before_state, scene['mapping'])
    clearance = robot_table_clearance(model, data)
    robot = robot_body_ids(model)
    changes = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) not in robot:
            continue
        active = bool(model.geom_contype[geom] or model.geom_conaffinity[geom])
        if not active:
            model.geom_rgba[geom, 3] = 0.
        else:
            model.geom_rgba[geom] = [1., .05, .05, 1.]
        changes.append(dict(geom_id=geom, name=model.geom(geom).name,
            collision_active=active, visibility='red collision geometry' if active else 'robot visual hidden'))
    option = mj.MjvOption()
    option.geomgroup[:] = 1
    view = scene['side_review_camera']
    camera = mj.MjvCamera()
    camera.lookat[:] = view['lookat_m']
    camera.distance = view['distance_m']
    camera.azimuth = view['azimuth_deg']
    camera.elevation = view['elevation_deg']
    renderer = mj.Renderer(model, height=480, width=640)
    path = root/f'{args.frame_id}.png'
    if path.exists() or (root/f'{args.frame_id}.json').exists():
        raise FileExistsError('calibration review must be a new immutable frame')
    try:
        renderer.update_scene(data, camera=camera, scene_option=option)
        _png(path, renderer.render())
    finally:
        renderer.close()
    if capture_state(world) != before_state:
        raise AssertionError('read-only review changed native state')
    record = dict(frame_id=args.frame_id, native_tick=world.tick, time_s=world.time,
        image=path.name, sha256=digest(path), source_snapshot=dict(path=str(snapshot), sha256=expected),
        camera=dict(kind='fixed-side-robot-collision-calibration', width=640, height=480, **view),
        robot_only_visibility_changes=changes, robot_table_clearance=clearance,
        object_appearance_and_state_unchanged=True, physics_advanced=False, review_only=True,
        source_sha256=digest(Path(__file__)))
    write_new(root/f'{args.frame_id}.json', record)
    print(json.dumps(dict(image=str(path), metadata=str(root/f'{args.frame_id}.json'), tick=world.tick,
        purpose='Actual robot collision geometry camera calibration, not hidden target pose'), indent=2))


if __name__ == '__main__':
    main()
