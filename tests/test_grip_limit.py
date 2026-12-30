"""A pinched block must hold while its weight is below what friction can carry, however light it is, and slide above that."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

legophys = pytest.importorskip('legophys')
if tuple(map(int, legophys.CONFIG.split('version=')[1].split()[0].split('.'))) < (0, 6, 23):
    pytest.skip('needs legophys 0.6.23 or later', allow_module_level=True)

SETTINGS = dict(LEGOPHYS_PROFILE='exact', LEGOPHYS_STICK_R1='1', LEGOPHYS_STICK_DESAXCE='0', LEGOPHYS_REST_REUSE='1', LEGOPHYS_STILL_PAIRS='1', LEGOPHYS_REST_LIMIT='1e-3',
                LEGOPHYS_FAST_ROWS='1', LEGOPHYS_GRIP_LOCAL='64', LEGOPHYS_GRIP_SETTLED='1e-2', LEGOPHYS_GRIP_TOL='1e-3')


WIDE = dict(LEGOPHYS_GRIP_WIDE='48', LEGOPHYS_NEAR_PAIRS='3e-3')
VERSION = tuple(map(int, legophys.CONFIG.split('version=')[1].split()[0].split('.')))
ways = pytest.mark.parametrize('more', [{}, pytest.param(WIDE, marks=pytest.mark.skipif(VERSION < (0, 6, 25), reason='needs legophys 0.6.25 or later'))], ids=['rounds', 'wide'])


def lift(friction, grams, more):
    result = subprocess.run([sys.executable, Path(__file__).with_name('grip_limit_run.py'), str(friction), str(grams)], env=os.environ | SETTINGS | more, capture_output=True, text=True)
    assert not result.returncode, result.stderr[-2000:]
    return json.loads(result.stdout)


@ways
@pytest.mark.parametrize('friction, grams', [(1, .1), (1, .2), (1, .5), (1, .8), (1, 1.06), (1, 1.45), (1, 5), (.1, .4), (.02, .2), (.02, .7), (.02, 1.06), (.02, 5), (.02, 145)])
def test_holds_below_the_friction_limit(friction, grams, more):
    result = lift(friction, grams, more)
    assert result['weight_over_capacity'] < 1 and not result['jumps'], result
    assert result['rose_mm'] == pytest.approx(result['hand_rose_mm'], abs=.5) and result['rose_mm'] > 59, result


@ways
def test_slides_above_the_friction_limit(more):
    held = lift(.02, 145, more)['weight_over_capacity']
    assert .95 < held < 1
    result = lift(.02, 145 / held * 1.04, more)
    assert result['rose_mm'] < result['hand_rose_mm'] - 3, result
