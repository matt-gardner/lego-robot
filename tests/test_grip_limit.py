"""A pinched block must hold while its weight is below what friction can carry, however light it is, and slide above that."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

legophys = pytest.importorskip('legophys')
if tuple(int(re.match(r'\d+', x)[0]) for x in legophys.CONFIG.split('version=')[1].split()[0].split('.')[:3]) < (0, 7, 0):
    pytest.skip('needs legophys 0.7 or later', allow_module_level=True)

SETTINGS = dict(LEGOPHYS_PROFILE='exact')


def lift(friction, grams):
    result = subprocess.run([sys.executable, Path(__file__).with_name('grip_limit_run.py'), str(friction), str(grams)], env=os.environ | SETTINGS, capture_output=True, text=True)
    assert not result.returncode, result.stderr[-2000:]
    return json.loads(result.stdout)


def known(friction, grams, why, always=True):
    return pytest.param(friction, grams, marks=pytest.mark.xfail(strict=always, reason=why))


# Both held in 0.6.26.
SQUEEZED_OUT = 'coming down, the finger presses the edge of the block with 22 N; below 0.3 g and that slippery it may shoot away before the grip closes'
EARLY = 'lets go between 140 and 145 g, 94-96 % of what ideal friction carries, also with 40 solver steps'


@pytest.mark.parametrize('friction, grams', [(1, .1), (1, .2), (1, .5), (1, .8), (1, 1.06), (1, 1.45), (1, 5), (.1, .4), known(.02, .2, SQUEEZED_OUT, always=False), (.02, .7), (.02, 1.06), (.02, 5), (.02, 140), known(.02, 145, EARLY)])
def test_holds_below_the_friction_limit(friction, grams):
    result = lift(friction, grams)
    assert result['weight_over_capacity'] < 1 and not result['jumps'], result
    assert result['rose_mm'] == pytest.approx(result['hand_rose_mm'], abs=.5) and result['rose_mm'] > 59, result


def test_slides_above_the_friction_limit():
    held = lift(.02, 140)['weight_over_capacity']
    assert .9 < held < 1
    result = lift(.02, 140 / held * 1.04)
    assert result['rose_mm'] < result['hand_rose_mm'] - 3, result
