import json
import threading

import pytest

from lego_data_fixture import lego_data  # noqa: F401
from so101.control_model.rolling_native_loader import HISTORY
from so101.control_model.rolling_resident import Snapshot
from so101.control_model.view_rows import RowReader, Rows, view_table


@pytest.fixture
def view(lego_data):
    for i in range(4):
        lego_data.recording(f'r{i}', frames=200, scale=.001 * (i + 1))
    return lego_data.view()[0]


def test_rows_are_read_on_demand_and_few_are_kept(view):
    reader = RowReader(view, keep=2)
    keys = view.report['train_segments']
    found = {key: Rows(reader, key, len(view.segment(key)[1])) for key in keys}
    assert not reader.alive and len(keys) >= 4
    for key, rows in found.items():
        assert rows[:] == view.segment(key)[1] and len(rows) == len(rows[:]) and rows[-1] == rows[len(rows) - 1]
    assert list(reader.recent) == keys[-2:] == [key for key in keys if key in reader.alive]


def test_a_change_stays_visible_while_its_list_is_held(view):
    reader = RowReader(view, keep=1)
    first, second = view.report['train_segments'][:2]
    held = reader.load(first)
    original = held[HISTORY]
    held[HISTORY] = dict(original, tick=-1)
    reader.load(second)  # Would push the first one out.
    assert reader.load(first) is held and Rows(reader, first, len(held))[HISTORY]['tick'] == -1
    held[HISTORY] = original
    del held
    reader.load(second)
    assert first not in reader.alive and reader.load(first)[HISTORY] == original


def test_lanes_may_read_at_the_same_time(view):
    reader, errors = RowReader(view, keep=1), []
    keys = view.report['train_segments']

    def read(shift):
        try:
            for i in range(20):
                key = keys[(i + shift) % len(keys)]
                assert reader.load(key)[0]['source_frame'] == view.report['segments'][key]['range'][0]
        except Exception as error:
            errors.append(error)

    lanes = [threading.Thread(target=read, args=(i,)) for i in range(4)]
    [lane.start() for lane in lanes]
    [lane.join() for lane in lanes]
    assert not errors


def test_the_saved_table_is_used_and_belongs_to_its_view(view, monkeypatch):
    first = Snapshot(view.root.parents[1])
    monkeypatch.setattr('so101.control_model.view_rows._build', None)
    again = Snapshot(view.root.parents[1])
    assert again.data == first.data and again.windows.parent == first.windows.parent
    path = next((view.root.parents[1] / 'indexes').iterdir())
    path.write_text(json.dumps(dict(json.loads(path.read_text()), revision='0' * 64)))
    with pytest.raises(ValueError, match='not the table'):
        view_table(view)
