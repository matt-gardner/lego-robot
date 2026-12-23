import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from exclude_recordings import mark


def test_only_the_exclusion_changes_and_it_can_be_undone(tmp_path):
    path = tmp_path / 'trajectory.json'
    original = json.dumps(dict(success=True, sft_exclusion=None, outcome=dict(note='x')), indent=1) + '\n'
    path.write_text(original)
    assert mark(path, 'too close', dry_run=True) == 'excluded' and path.read_text() == original
    assert mark(path, 'too close') == 'excluded' and json.loads(path.read_text()) == dict(json.loads(original), sft_exclusion='too close')
    assert mark(path, 'too close') == 'already done'
    assert mark(path, 'covered').startswith('left alone') and mark(path, 'covered', undo=True).startswith('left alone')
    assert mark(path, 'too close', undo=True) == 'cleared' and path.read_text() == original
    assert list(tmp_path.iterdir()) == [path]
