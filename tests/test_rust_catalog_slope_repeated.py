"""3037 repetition holdout: all three real annular supports are required."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import prove_source_faces, validate_exact_sections
from test_rust_catalog_slope import ATTACHMENTS, independent_CAD, signed_moments


@pytest.fixture(scope='module')
def proof():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original 3037 repeated-support holdout')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3037')
    return slope.prove_slope_source(root,entry)


def test_original_holdout_repeated_bores_full_bounds_closed_source_and_independent_CAD(proof):
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    assert proof['coverage']['source_triangles'] == 792
    assert len(proof['cells']) == 58
    source = signed_moments(proof['reference_triangles_m'])
    cad = signed_moments(independent_CAD(40,(8,6),(-30,-10,10,30),(-20,0,20)))
    assert source[0] == pytest.approx(cad[0],rel=1e-12)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(cad[0],rel=1e-12)
    np.testing.assert_allclose(source[1],cad[1],atol=1e-15)
    np.testing.assert_allclose(source[2],cad[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,cad[2],rtol=1e-11,atol=1e-20)
    points = np.vstack([rc.shape_points(s) for s in proof['shapes']])
    np.testing.assert_allclose([points.min(0),points.max(0)],
                              [[-.016,-.012,-.0096],[.016,.004,.0016]],rtol=0,atol=1e-18)
    probes = slope.labelled_material_probes(proof)
    assert probes['status'] == 'passed' and len(probes['probes']) == 30
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


def test_missing_repeated_support_is_not_accepted_as_same_envelope(proof):
    # Shell6 + three16-sector annuli + four studs. Remove the entire first
    # annulus, not just its bottom cap; bounds and overall box stay identical.
    candidate = proof['cells'][:6]+proof['cells'][22:]
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
        prove_source_faces(candidate,proof['source_triangles_ldu'],attachment_planes=ATTACHMENTS)
