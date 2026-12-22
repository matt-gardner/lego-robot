import json
import math

import numpy as np
import pytest

from so101.pile_catalog import digest, publish_catalog
from so101.pile_state import find_pile, load_pile

PAYLOAD = b'{"part_id":"3001","shapes":[]}'
POSE = [0., 0., .01, 1., 0., 0., 0.]


def write_pile(root, name='pile_0001', **changes):
    path = root / 'piles' / name / 'pile.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'plan': [{'part_id': '3001'}], 'final_poses_xyzwxyz': [POSE], **changes}))
    return path


@pytest.fixture
def data(tmp_path):
    (tmp_path / 'data/catalog').mkdir(parents=True)
    return tmp_path / 'data'


def publish(data, payload=PAYLOAD):
    return publish_catalog(data / 'catalog/rust-pile-catalogs', {'3001': digest(payload)}, lambda _: payload)[0]


def test_versions_resolve_by_id(data):
    first, second = publish(data), publish(data, PAYLOAD + b'\n')
    assert first != second
    assert load_pile(write_pile(data, 'pile_0001', catalog_id=first)).part_bytes == (PAYLOAD,)
    assert load_pile(write_pile(data, 'pile_0002', catalog_id=second)).part_bytes == (PAYLOAD + b'\n',)
    store = data / 'catalog/rust-pile-catalogs'
    assert publish_catalog(store, {'3001': digest(PAYLOAD)}, lambda _: pytest.fail('already published'))[0] == first


def test_older_pile_takes_its_catalog_from_the_flat_index(data):
    path = write_pile(data)
    (data / '.rust-pile-flat-index.json').write_text(json.dumps({'piles': [{'pile': 'pile_0001', 'catalog_id': publish(data)}]}))
    pile = load_pile(path.parent)
    assert pile.parts == [{'part_id': '3001', 'shapes': []}] and pile.sha256 == digest(path.read_bytes())
    np.testing.assert_array_equal(pile.poses, [POSE])
    assert find_pile(data / 'piles', pile.sha256) is pile
    with pytest.raises(ValueError, match='not published'):
        find_pile(data / 'piles', '0' * 64)


@pytest.mark.parametrize('changes, message', [
    ({'plan': [{'part_id': '3001', 'manifest_sha256': '0' * 64}]}, 'manifest hash mismatch'),
    ({'final_poses_xyzwxyz': [[0., 0., 0., 2., 0., 0., 0.]]}, 'invalid settled pose'),
    ({'final_poses_xyzwxyz': [[0., 0., None, 1., 0., 0., 0.]]}, 'must be real'),
    ({'catalog_id': None}, 'invalid pile catalog ID'),
])
def test_bad_pile_is_rejected(data, changes, message):
    path = write_pile(data, **{'catalog_id': publish(data), **changes})
    with pytest.raises((ValueError, TypeError), match=message):
        load_pile(path)


def test_changed_file_is_not_served_from_cache(data):
    path = write_pile(data, catalog_id=publish(data))
    before = load_pile(path)
    doc = json.loads(path.read_text())
    doc['final_poses_xyzwxyz'][0][0] = math.pi
    path.write_text(json.dumps(doc))
    assert load_pile(path).poses[0, 0] == math.pi and before.poses[0, 0] == 0
