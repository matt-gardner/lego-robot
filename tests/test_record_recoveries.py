"""The recovery script keeps piles held out for validation out of the dataset."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from lego_data_fixture import lego_data  # noqa: F401
import record_recoveries


@pytest.mark.parametrize('note', ['held_piles.json', 'next_validation_piles.json'])
def test_nothing_is_saved_from_a_rollout_on_a_held_pile(lego_data, monkeypatch, tmp_path, note):  # noqa: F811
    lego_data.recording('train')
    folder = lego_data.recording('start', pile='pile_0002')
    lego_data.view(held=['nothing'])
    sha = json.loads((folder / 'trajectory.json').read_text())['pile_sha256']
    piles = {'pile_0002': sha}
    (lego_data.root / 'sft' / note).write_text(json.dumps(dict(later=piles) if note == 'held_piles.json' else piles))
    trials = tmp_path / 'trials'
    trials.mkdir()
    np.savez(trials / 'one.npz', time_s=[0.])
    (tmp_path / 'starts.json').write_text(json.dumps(dict(starts=[dict(id='one', trajectory='pile_0002/traj_start')])))
    (tmp_path / 'policy.json').write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['record_recoveries.py', *map(str, (lego_data.root, trials, tmp_path / 'log.jsonl', '--starts', tmp_path / 'starts.json',
                                                                          '--policy', tmp_path / 'policy.json', '--save'))])
    with pytest.raises(SystemExit, match='held out for validation'):
        record_recoveries.main()
