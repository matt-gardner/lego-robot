"""Sets of corrections are joined by links; a motion that two sets have is taken once, from the group."""
import json
from pathlib import Path
import shutil
import sys

import pytest

pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from combine_corrections import choose  # noqa: E402
from lego_data_fixture import lego_data  # noqa: E402,F401
from test_corrections import correct, main_view  # noqa: E402


def test_a_motion_in_two_sets_is_taken_once_and_from_its_group(lego_data):  # noqa: F811
    main_view(lego_data)
    single = correct(lego_data, 'single', state='s')
    correct(lego_data, 'other', decision=1)
    second = lego_data.root / 'corrections/second/trajectories' / single.parent.name / 'traj_grouped'
    second.parent.mkdir(parents=True)
    shutil.copytree(single, second)
    doc = json.loads((second / 'trajectory.json').read_text())
    doc.update(trajectory_id='traj_grouped', recording_id='grouped')
    doc['correction']['same_state'] = dict(id='s')
    (second / 'trajectory.json').write_text(json.dumps(doc))
    chosen, repeated = choose([lego_data.root / 'corrections/first', lego_data.root / 'corrections/second'])
    assert repeated == 1 and sorted(name.split('/')[1] for name in chosen) == ['traj_grouped', 'traj_other']
