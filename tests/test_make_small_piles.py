"""New small piles: where parts drop, and how accepted piles are named and staged."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import make_small_piles as small


def write_pile(folder, shift, passed=True, count=2, overlap=.01):
    folder.mkdir(parents=True)
    doc = dict(passed=passed, deepest_overlap_mm=overlap, plan=[dict(part_id='3001', manifest_sha256='a' * 64)] * count,
               final_poses_xyzwxyz=[[shift, i * .1, 0., 1., 0., 0., 0.] for i in range(count)])
    (folder / 'pile.json').write_text(json.dumps(doc))


def accept(run, *piles):
    (run / 'accepted.json').write_text(json.dumps(dict(accepted=[dict(pile=pile) for pile in piles])))


def test_staging_takes_new_names_and_leaves_out_known_starts(tmp_path):
    data, staged, run = tmp_path / 'data', tmp_path / 'staged', tmp_path / 'run'
    write_pile(data / 'piles/pile_0007', .1)
    write_pile(run / 'seed_1/pile_0001', .1)  # Exactly like the published one.
    write_pile(run / 'seed_2/pile_0001', .2)
    write_pile(run / 'seed_3/pile_0001', .3)
    write_pile(run / 'seed_4/pile_0001', .4)  # Rejected by a later check, so not in the list.
    accept(run, 'seed_1/pile_0001', 'seed_2/pile_0001', 'seed_3/pile_0001')
    assert list(small.stage(data, staged, [run])) == ['pile_0008', 'pile_0009']
    assert (staged / 'pile_0008/pile.json').read_bytes() == (run / 'seed_2/pile_0001/pile.json').read_bytes()
    assert small.stage(data, staged, [run]) == {}  # A second run adds nothing.
    assert [path.name for path in (data / 'piles').iterdir()] == ['pile_0007']


def test_staging_leaves_out_parts_pressed_into_each_other(tmp_path):
    write_pile(tmp_path / 'run/seed_1/pile_0001', .1, overlap=.39)
    write_pile(tmp_path / 'run/seed_2/pile_0001', .2, overlap=.24)
    accept(tmp_path / 'run', 'seed_1/pile_0001', 'seed_2/pile_0001')
    added = small.stage(tmp_path / 'data', tmp_path / 'staged', [tmp_path / 'run'])
    assert [source for source, _ in added.values()] == [str(tmp_path / 'run/seed_2/pile_0001')]


def test_publishing_only_adds(tmp_path):
    data, staged = tmp_path / 'data', tmp_path / 'staged'
    write_pile(data / 'piles/pile_0007', .1)
    for i in (1, 2):
        write_pile(tmp_path / f'run/seed_{i}/pile_0001', i * .2)
    accept(tmp_path / 'run', 'seed_1/pile_0001', 'seed_2/pile_0001')
    small.stage(data, staged, [tmp_path / 'run'])
    old = (data / 'piles/pile_0007/pile.json').read_bytes()
    assert small.publish(data, staged) == ['pile_0008', 'pile_0009']
    assert small.publish(data, staged) == []
    assert sorted(path.name for path in (data / 'piles').iterdir()) == ['pile_0007', 'pile_0008', 'pile_0009']
    assert (data / 'piles/pile_0007/pile.json').read_bytes() == old
    (data / 'piles/pile_0008/pile.json').write_text('another')
    with pytest.raises(SystemExit):
        small.publish(data, staged)
    assert (data / 'piles/pile_0008/pile.json').read_text() == 'another'


@pytest.mark.parametrize('wrong', (dict(passed=False), dict(count=131)))
def test_staging_refuses_failed_and_big_piles(tmp_path, wrong):
    write_pile(tmp_path / 'run/seed_1/pile_0001', .1, **wrong)
    accept(tmp_path / 'run', 'seed_1/pile_0001')
    with pytest.raises(SystemExit):
        small.stage(tmp_path / 'data', tmp_path / 'staged', [tmp_path / 'run'])


def test_scattered_parts_drop_within_reach_and_inside_the_rim(monkeypatch):
    pytest.importorskip('legophys')
    import build_large_catalog_piles as generator

    plain = generator.sample_xy(np.random.default_rng(3), .04)
    assert np.array_equal(plain, np.random.default_rng(3).uniform(-.04, .04, 2))  # Heaps keep their random stream.
    monkeypatch.setattr(generator, 'ANNULUS', (-.22, 0., .155, .275, .38))
    rng = np.random.default_rng(0)
    points = np.array([generator.sample_xy(rng, .3) for _ in range(500)])
    reach = np.hypot(points[:, 0] + .22, points[:, 1])
    assert reach.min() >= .155 and reach.max() <= .275 and np.abs(points).max() <= .38
    monkeypatch.setattr(generator, 'USE_RIM', True)
    flat, tall = np.array([[-.01, -.01, 0.], [.01, .01, .01]]), np.array([[-.01, -.01, 0.], [.01, .01, .06]])
    near = [np.array([.36, 0.]) + corner[:2] for corner in (flat[0], flat[1])]
    assert generator.clears_rim(flat, *near) and not generator.clears_rim(tall, *near)
