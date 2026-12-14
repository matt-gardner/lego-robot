"""Deterministic geometry contracts only; no production collection."""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from so101.rust_curriculum import lineage, separate_xy, strategy_contract, transformed_bounds, load_checked_index
from so101.rust_demonstrations import catalog_cell_vertices, append_catalog_body, digest, family_split


def box_part():
    return {"part_id": "fixture", "shapes": [{"kind": "box", "half_extents_m": [.004, .008, .002],
        "pose": {"xyz": [.003, -.002, -.005], "quat": [1., 0, 0, 0]}}],
        "inertial": {"mass_kg": .001, "center_of_mass_m": [.003, -.002, -.005],
            "principal_axes_wxyz": [1., 0, 0, 0], "diagonal_kg_m2": [1e-8, 2e-8, 2e-8], "model": "fixture"},
        "material": {"friction": .5}}


def test_exact_box_bounds_respect_noncentered_origin_and_composed_rotation():
    part = box_part()
    assert np.allclose(transformed_bounds(part), [[-.001, -.010, -.007], [.007, .006, -.003]])
    q = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
    bounds = transformed_bounds(part, xyz=[.2, 0, .1], wxyz=q)
    assert np.allclose(bounds, [[.194, -.001, .093], [.210, .007, .097]])


def test_emit_box_as_box_not_unverified_wholepart_convex_hull():
    root = ET.fromstring('<mujoco><asset/><worldbody/></mujoco>')
    append_catalog_body(root.find('worldbody'), root.find('asset'), 'fixture', box_part(), [0, 0, .02], [1, 0, 0, 0])
    geom = root.find('.//geom')
    assert geom.get('type') == 'box' and geom.get('mesh') is None
    assert geom.get('group') == '2' and geom.get('contype') == geom.get('conaffinity') == '1'
    assert np.allclose(np.fromstring(geom.get('size'), sep=' '), [.004, .008, .002])
    assert np.allclose(np.fromstring(geom.get('pos'), sep=' '), [.003, -.002, -.005])
    assert root.find('.//inertial').get('mass') == '0.001'


def test_unsupported_geometry_has_no_fallback():
    with pytest.raises(ValueError, match='unsupported explicit catalog cell'):
        catalog_cell_vertices({'kind': 'arbitrary_hollow_tube'})
    with pytest.raises(ValueError, match='half extents'):
        catalog_cell_vertices({'kind': 'box', 'half_extents_m': [0, .01, .01]})


def test_strategy_is_geometry_candidate_never_grasp_qualified():
    part = box_part(); part['shapes'][0]['half_extents_m'] = [.004, .004, .006]
    entry = {'family': 'brick', 'grasp_strategy': {'status': 'unsupported_unproven'}}
    result = strategy_contract(entry, part)
    assert result['status'] == 'unvalidated_geometry_candidate'
    assert result['physical_strategy_qualified'] is False
    assert result['catalog_grasp_strategy']['status'] == 'unsupported_unproven'
    entry['family'] = 'tile'
    assert strategy_contract(entry, part)['status'] == 'unsupported_missing_grasp_strategy'


def test_family_lineage_keeps_stage_target_controller_siblings_together():
    a, b = lineage(1, 'robot'), lineage(2, 'robot')
    assert a != b and a == lineage(1, 'robot')
    items = [{'episode_id': f'{family}-{stage}-{target}', 'family_id': family}
             for family in [a, b] for stage in [1, 3] for target in ['brick', 'round']]
    split = family_split(items)
    for family in [a, b]:
        containing = [group for group in split['episodes'].values() if any(item.startswith(family) for item in group)]
        assert len(containing) == 1 and sum(item.startswith(family) for item in containing[0]) == 4


def test_constructive_aabb_margin_is_not_claimed_physical_settlement():
    a = np.array([[0, 0, 0], [.01, .01, .01]])
    assert not separate_xy(a, a+[.015, 0, 0])
    assert separate_xy(a, a+[.02, 0, 0])


def test_blocked_recipe_cannot_enter_native_collector(tmp_path):
    pytest.importorskip('legophys')
    from so101.rust_demonstrations import collect_trace_seed
    path = tmp_path/'recipe.json'
    path.write_text(json.dumps({'collection_gate': {'blocked': True}}))
    with pytest.raises(ValueError, match='blocked from collection'):
        collect_trace_seed(path, tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


def test_pinned_catalog_integrity_and_prepared_contract_when_requested():
    import os
    location = os.environ.get('LEGO_RUST_CURRICULUM_MANIFEST')
    if not location:
        pytest.skip('set LEGO_RUST_CURRICULUM_MANIFEST for actual prepared recipe integration')
    manifest_path = Path(location); root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    catalog_path = Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v1/release-007-scoped-index.json')
    catalog = load_checked_index(catalog_path, manifest['catalog_index_sha256'])
    assert len(catalog['parts']) == 15 and '3001' not in catalog['parts']
    with pytest.raises(ValueError, match='index hash mismatch'):
        load_checked_index(catalog_path, '0'*64)
    assert manifest['physics_rollouts'] == manifest['qualified_episodes'] == 0
    assert not manifest['collection_ready'] and not manifest['admitted']
    assert len(manifest['recipes']) == 4
    for record in manifest['recipes']:
        path = root/record['path']; assert digest(path) == record['sha256']
        recipe = json.loads(path.read_text())
        assert recipe['collection_gate']['blocked'] and not recipe['collection_ready']
        assert recipe['physical_qualification'] == 'not_run'
        assert recipe['camera_contract']['camera_name'] == 'wrist_cam'
        assert (recipe['camera_contract']['width'], recipe['camera_contract']['height']) == (320, 240)
        assert recipe['fk_preflight']['waypoints_checked'] == 110
        assert recipe['strategy']['physical_strategy_qualified'] is False
        for index, a in enumerate(recipe['objects']):
            for b in recipe['objects'][:index]:
                assert separate_xy(np.array(a['world_bounds_m']), np.array(b['world_bounds_m']))


def test_actual_fullarm_preflight_rejects_deliberate_obstacle_overlap_when_requested():
    import os
    location = os.environ.get('LEGO_RUST_CURRICULUM_MANIFEST')
    if not location:
        pytest.skip('set LEGO_RUST_CURRICULUM_MANIFEST for negative geometric preflight')
    import mujoco as mj
    from so101.rust_curriculum import fk_preflight
    manifest_path = Path(location)
    manifest = json.loads(manifest_path.read_text())
    record = next(item for item in manifest['recipes'] if item['stage'] == 'objects-3')
    recipe = json.loads((manifest_path.parent/record['path']).read_text())
    model = mj.MjModel.from_xml_path(recipe['scene']['path']); data = mj.MjData(model)
    qpos = np.array(recipe['initial_qpos']); data.qpos[:] = qpos; mj.mj_forward(model, data)
    obstacle = model.body('distractor_1').id
    adr = int(model.jnt_qposadr[model.body_jntadr[obstacle]])
    qpos[adr:adr+3] = data.geom_xpos[model.geom('fixed_jaw_box1').id]
    report = fk_preflight(model, qpos, [{'goal_radians': recipe['script']['joint_targets_rad'][0]}],
                          [item['instance_id'] for item in recipe['objects']])
    assert not report['passed']
    assert 'planned_arm_distractor_overlap' in report['reasons']
    assert report['maximum_arm_distractor_overlap_m'] > .001


def test_deterministic_multishape_preparation_is_fk_only_when_requested(tmp_path, monkeypatch):
    import os
    location = os.environ.get('LEGO_RUST_CURRICULUM_MANIFEST')
    if not location:
        pytest.skip('set LEGO_RUST_CURRICULUM_MANIFEST for FK-only deterministic preparation')
    import mujoco as mj
    from so101.rust_curriculum import prepare_family
    manifest = json.loads(Path(location).read_text())
    catalog = load_checked_index(Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v1/release-007-scoped-index.json'),
                                 manifest['catalog_index_sha256'])
    source_recipe = json.loads((Path(location).parent/manifest['recipes'][0]['path']).read_text())
    template = Path(os.environ['LEGO_RUST_SIMPLE_TEMPLATE'])
    assets = Path(os.environ['LEGO_RUST_SIMPLE_ASSETS'])
    def forbidden(*args, **kwargs):
        raise AssertionError('curriculum preparation must not advance retired MuJoCo dynamics')
    monkeypatch.setattr(mj, 'mj_step', forbidden)
    a = prepare_family(catalog, template, assets, tmp_path/'a', 7, '3005', ['3024', '3068b'])
    b = prepare_family(catalog, template, assets, tmp_path/'b', 7, '3005', ['3024', '3068b'])
    assert len(a) == len(b) == 2
    for left, right in zip(a, b):
        assert left['family_id'] == right['family_id']
        assert left['objects'] == right['objects']
        assert left['script'] == right['script']
        assert left['scene']['sha256'] == right['scene']['sha256']
        assert left['camera_contract'] == right['camera_contract']
        assert not left['collection_ready']
        assert left['strategy']['physical_strategy_qualified'] is False
    assert a[0]['family_id'] == a[1]['family_id']
