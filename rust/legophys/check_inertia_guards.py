"""Verify compiled welded arm inertia agrees with the native canonical reader."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj

from legophys.mjcf_scene import load
from check_api import state


def check(trace_path, characterize=False):
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    source = collection / 'families' / Path(trace['entry']['root']).name / 'model.xml'
    assets = collection.parents[1] / 'assets/robot-model/assets'
    q = trace['rows'][0]['pre_qpos']
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        baseline, _, _, _ = load(source, assets, q)
        baseline.step(1)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'model.xml'
            for mode in ('camera_mass', 'camera_offset', 'camera_renamed', 'extra_payload'):
                tree = ET.parse(source)
                camera = tree.find(".//body[@name='camera_mount']")
                if mode == 'camera_mass':
                    camera.find("geom[@type='mesh']").set('mass', '0.024')
                elif mode == 'camera_offset':
                    camera.set('pos', '.01 0 0')
                elif mode == 'camera_renamed':
                    camera.set('name', 'renamed_payload')
                else:
                    payload = ET.SubElement(tree.find(".//body[@name='upper_arm']"),
                                            'body', name='extra_payload', pos='.01 .02 .03')
                    ET.SubElement(payload, 'geom', type='box', size='.001 .002 .003',
                                  mass='.001', contype='0', conaffinity='0')
                tree.write(path)
                try:
                    world, _, _, _ = load(path, assets, q)
                except ValueError as error:
                    assert 'compiled arm inertia mismatch' in str(error), error
                    print(f'{mode}: rejected ({error})')
                else:
                    world.step(1)
                    print(f'{mode}: ACCEPTED; same native step as baseline={state(world) == state(baseline)}')
                    if not characterize:
                        raise AssertionError(f'unsupported welded inertia {mode} accepted')
            # A zero-mass visual child adds no inertial semantics; don't reject
            # scenes just because their body hierarchy has another fixed node.
            tree = ET.parse(source)
            payload = ET.SubElement(tree.find(".//body[@name='upper_arm']"),
                                    'body', name='massless_marker', pos='.01 .02 .03')
            ET.SubElement(payload, 'geom', type='sphere', size='.001', mass='0',
                          contype='0', conaffinity='0')
            tree.write(path)
            world, _, _, _ = load(path, assets, q)
            world.step(1)
            assert state(world) == state(baseline)
            print('Canonical and massless visual child: accepted, exact native continuation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', type=Path)
    parser.add_argument('--characterize', action='store_true')
    args = parser.parse_args()
    check(args.trace.resolve(), args.characterize)
