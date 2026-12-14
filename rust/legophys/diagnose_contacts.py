"""Bound a cold static/convex discrepancy using the exact decoded proxy vertices.

Uses MuJoCo only to compile/decode and map poses; never advances its dynamics.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from legophys import World
import legophys._native as native
import legophys.mjcf_scene as decoder


def rotation(q):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, np.asarray(q, dtype=float))
    return matrix.reshape(3, 3)


def investigate(folder, episode_id, output=None, fixture=None, audit_fresh_step=False):
    episode = json.loads((folder / 'episodes' / episode_id / 'episode.json').read_text())
    evidence = json.loads((folder / f'overlap-investigation-{episode_id[:8]}.json').read_text())
    source = Path(episode['scene']['xml_path'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    assets = Path(episode['scene']['assets'][0]['path']).parent
    state = evidence['state']
    q = state['joint_positions_rad'] + sum(state['body_poses_xyz_wxyz'], [])
    captured = {}

    class Capture:
        @staticmethod
        def from_compiled(xml, description):
            captured.update(xml=xml, description=json.loads(description))
            return World.from_compiled(xml, description)

    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        with patch.object(decoder, 'World', Capture):
            world, _, _, _ = decoder.load(source, assets, q)
        before = world.save()
        full = world.current_contacts()
        assert before == world.save()
        description = captured['description']
        table = description['fixed']
        # This diagnostic is deliberately limited to the reported horizontal
        # table plane, not a purported arbitrary compound distance algorithm.
        planes = [g for g in table if g['kind'] == 'plane']
        assert len(planes) == 1, table
        np.testing.assert_allclose(planes[0]['pose']['quat'], [1, 0, 0, 0], atol=1e-12)
        top = planes[0]['pose']['xyz'][2]
        # This scene also has a tiny static backing box one metre below the
        # tabletop. Verify it is separated rather than ignoring arbitrary walls.
        for fixed in table:
            if fixed is planes[0]:
                continue
            assert fixed['kind'] == 'box'
            np.testing.assert_allclose(fixed['pose']['quat'], [1, 0, 0, 0], atol=1e-12)
            assert fixed['pose']['xyz'][2] + fixed['size'][2] < top - .5
        worst = min(full, key=lambda x: x[2])
        original = min(evidence['cold_pile'], key=lambda x: x[2])
        assert original[0] == 0
        body_id = original[1]
        target = next((row for row in full if row[:2] == (0, body_id)), (0, body_id, 0.))
        part = description['objects'][body_id-1]
        pose = part['pose']
        if fixture:
            fixture.write_text(json.dumps(dict(source_xml_sha256=episode['scene']['xml_sha256'],
                source_episode=episode_id, source_scope='existing compiled collision proxy; not source-material geometry',
                fixed=table, object=part), separators=(',', ':'), allow_nan=False) + '\n')
        rows = []
        for index, geom in enumerate(part['geoms']):
            assert geom['kind'] == 'mesh', 'this probe needs explicit convex proxy vertices'
            vertices = np.asarray(geom['vertices'])
            local = vertices @ rotation(geom['pose']['quat']).T + geom['pose']['xyz']
            points = local @ rotation(pose['quat']).T + pose['xyz']
            single = copy.deepcopy(description)
            single['objects'] = [dict(part, geoms=[geom])]
            single['body_names'] = [f'probe_{index}']
            single['qpos_offsets'] = []
            isolated = World.from_compiled(captured['xml'], json.dumps(single))
            contacts = isolated.current_contacts()
            static_contacts = []
            for fixed_index, fixed in enumerate(table):
                single['fixed'] = [fixed]
                probe = World.from_compiled(captured['xml'], json.dumps(single))
                static_contacts.append(dict(static_child=fixed_index, kind=fixed['kind'], contacts=probe.current_contacts()))
            rows.append(dict(subshape=index, vertices=len(vertices), static_child_contacts=static_contacts,
                             bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
                             upward_separating_translation_m=max(0., top-points[:, 2].min()),
                             cold_contacts=contacts))
        # Moving every proxy vertex strictly above the table is a constructive
        # separating translation. It disproves a larger minimum-depth claim
        # without requiring the source material mesh or a second solver.
        bound = max(row['upward_separating_translation_m'] for row in rows)
        fresh_step = None
        if audit_fresh_step:
            probe = World.restore(world.save())  # This new build's fresh snapshot only.
            before_pose = probe.poses()[body_id-1]
            peak = probe.step(1)
            fresh_step = dict(peak_solve_depth_m=peak, before_pose=before_pose,
                              after_pose=probe.poses()[body_id-1],
                              solver_methods=probe.solver_contact_methods() if hasattr(probe, 'solver_contact_methods') else None,
                              cached_static_target=[c for c in probe.contacts() if c[:2] == (0, body_id)])
        result = dict(episode=episode_id, source_xml_sha256=episode['scene']['xml_sha256'],
                      native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                      fresh_native_first_step=fresh_step,
                      captured_tick=evidence['tick'], reconstructed_tick=world.tick,
                      reconstruction_scope='cold same proxy geometry at stored poses; not snapshot continuation',
                      full_cold_worst=worst, target_cold_contact=target, original_evidence_contact=original,
                      query_methods=world.current_contacts_with_methods() if hasattr(world, 'current_contacts_with_methods') else None,
                      table_top_m=top, maximum_upward_separating_translation_m=bound,
                      reported_to_constructive_bound_ratio=(-target[2]/bound if bound else None),
                      body_id=body_id, body_name=episode['mapping']['body_names'][body_id-1],
                      proxy_subshapes=len(rows), subshapes=rows)
        if output:
            output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        summary = {k: v for k, v in result.items() if k not in ('subshapes', 'query_methods', 'fresh_native_first_step')}
        if fresh_step is not None:
            summary['fresh_native_first_step'] = {k:v for k,v in fresh_step.items() if k != 'solver_methods'}
            summary['fresh_native_first_step']['solver_method_count'] = len(fresh_step['solver_methods'] or [])
        print(json.dumps(summary))
        print('Worst isolated convex proxy:', json.dumps(min(rows, key=lambda r: min(
            [c[2] for c in r['cold_contacts']] or [0.]))))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('episode_id')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fixture', type=Path, help='export exact minimal static/body geometry, no caches or arm')
    parser.add_argument('--audit-fresh-step', action='store_true', help='also measure native first solve from a fresh same-build state')
    args = parser.parse_args()
    investigate(args.folder, args.episode_id, args.output, args.fixture, args.audit_fresh_step)
