"""Negative compiled-scene semantic checks; no MuJoCo dynamics fallback."""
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
            for name, value in [('gravity', 'disable'), ('contact', 'disable'),
                                ('actuation', 'disable'), ('constraint', 'disable'),
                                ('damper', 'disable'), ('energy', 'enable')]:
                tree = ET.parse(source)
                option = tree.find('option')
                flag = option.find('flag')
                if flag is None:
                    flag = ET.SubElement(option, 'flag')
                flag.set(name, value)
                tree.write(path)
                try:
                    world, _, _, _ = load(path, assets, q)
                except ValueError as error:
                    assert 'option flags' in str(error), error
                    print(f'{name}={value}: rejected ({error})')
                else:
                    world.step(1)
                    ignored = state(world) == state(baseline)
                    print(f'{name}={value}: ACCEPTED; same native step as baseline={ignored}')
                    if not characterize:
                        raise AssertionError(f'unsupported option flag {name}={value} accepted')
            # Parent filtering is implemented in self_pairs, not rejected with
            # unsupported dynamics flags. Explicit defaults also remain legal.
            for attrs in ({'filterparent': 'disable'}, {'gravity': 'enable', 'contact': 'enable'}):
                tree = ET.parse(source)
                option = tree.find('option')
                flag = option.find('flag')
                if flag is None:
                    flag = ET.SubElement(option, 'flag')
                flag.attrib.update(attrs)
                tree.write(path)
                world, _, _, _ = load(path, assets, q)
                assert world.dt == baseline.dt
                print(f'Supported option flags {attrs}: accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', type=Path)
    parser.add_argument('--characterize', action='store_true',
                        help='report historical acceptance rather than require rejection')
    args = parser.parse_args()
    check(args.trace.resolve(), args.characterize)
