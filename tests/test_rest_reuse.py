"""Reuse of the contact solve for pieces at rest (LEGOPHYS_REST_REUSE), and the impulse ledger beside it."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

legophys = pytest.importorskip('legophys')
if not hasattr(legophys.World, 'rest_counts'):
    pytest.skip('needs legophys 0.6.20 or later', allow_module_level=True)


# Needs 0.6.21 (the last one 0.6.22); earlier engines ignore these.
STILL = dict(LEGOPHYS_STILL_PAIRS='1', LEGOPHYS_REST_LIMIT='1e-3', LEGOPHYS_GRIP_SWEEPS='4', LEGOPHYS_GRIP_TOL='1e-3')
needs_still = pytest.mark.skipif(tuple(map(int, legophys.CONFIG.split('version=')[1].split()[0].split('.'))) < (0, 6, 21), reason='needs legophys 0.6.21 or later')


def engine(*arguments, reuse, **more):
    settings = dict(LEGOPHYS_PROFILE='exact', LEGOPHYS_STICK_R1='1', LEGOPHYS_STICK_DESAXCE='0', LEGOPHYS_REST_REUSE=str(int(reuse))) | more
    result = subprocess.run([sys.executable, Path(__file__).with_name('rest_reuse_run.py'), *map(str, arguments)],
                            env=os.environ | settings, capture_output=True, text=True)
    assert not result.returncode, result.stderr[-2000:]
    return json.loads(result.stdout)


@pytest.mark.parametrize('reuse', [False, True])
def test_the_ledger_changes_no_motion(reuse):
    without, with_ledger = (engine('motion', ledger, reuse=reuse) for ledger in (0, 1))
    assert with_ledger == without
    assert (with_ledger['counts'][0] > 0) == reuse


def test_the_ledger_accounts_for_the_whole_weight_of_reused_pieces():
    report = engine('balance', reuse=True)
    assert report['reused'] and not report['solved'] and report['still'] == report['pieces'], report
    assert report['force'] < 1e-4 and report['moment'] < 1e-4 < report['largest_couple'], report  # A lost couple would show.


def test_a_world_is_the_same_whatever_was_built_before_it():
    assert engine('sequence', '0', reuse=True) == engine('sequence', '.01,.02,.01,0', reuse=True)


@needs_still
def test_still_pairs_and_the_ledger_agree():
    without, with_ledger = (engine('motion', ledger, reuse=True, **STILL) for ledger in (0, 1))
    assert with_ledger == without and without['counts'][0] > 0
    report = engine('balance', reuse=True, **STILL)
    assert report['reused'] and not report['solved'] and report['still'] == report['pieces'], report
    assert report['force'] < 1e-3 and report['moment'] < 1e-3 < report['largest_couple'], report
    assert engine('sequence', '0', reuse=True, **STILL) == engine('sequence', '.01,.02,.01,0', reuse=True, **STILL)


@needs_still
@pytest.mark.parametrize('more', [{}, STILL])
def test_a_saved_grip_goes_on_exactly(more):
    for whole, fresh, used in engine('resume', reuse=True, **more):
        assert whole == fresh == used


@needs_still
def test_one_body_s_impulses_equal_the_ledger():
    assert engine('impulses', reuse=True, **STILL) == dict(different=0, kinds=['arm', 'pile', 'static'])


@needs_still
def test_a_block_barely_beyond_the_friction_limit_still_slides():
    pytest.importorskip('scipy')
    for share in ('.99', '1.001'):
        full, still = engine('slide', share, reuse=False), engine('slide', share, reuse=True, **STILL)
        assert still['moved_mm'] == pytest.approx(full['moved_mm'], abs=1e-3, rel=1e-3), (share, full, still)
        assert full['moved_mm'] == pytest.approx(full['textbook_mm'], abs=2e-2, rel=1e-2), (share, full)
        assert (still['counts'][0] > 0) == (share == '.99'), (share, still)
