"""Reserved validation piles: never in training, and the only place new validation recordings come from."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import collect_trajectories as collect
import publish_sft_view
import validation_piles
from lego_data_fixture import lego_data  # noqa: F401
from so101.control_model.dense_validation import spread, summarize
from so101.sft_view import WAITING, SftView, add_new, current, held_sets, next_validation_piles, publish, reserve_validation


def report_of(data):
    report = SftView(data.root / 'sft/revisions' / current(data.root / 'sft')).report
    del report['successful_episodes']
    return report


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['validation_piles.py', *map(str, args)])
    validation_piles.main()


def split(data):
    report = report_of(data)
    held = {key.rsplit('/', 1)[0] for key in report['validation_segments']}
    return ({n for n, r in report['recordings'].items() if r['trajectory'] not in held}, {n for n, r in report['recordings'].items() if r['trajectory'] in held})


@pytest.fixture
def reserved(lego_data, monkeypatch):  # noqa: F811
    """Piles 1-2 have training recordings, 3 a logged attempt, 4-5 are free, 6 is too big."""
    lego_data.recording('a', pile='pile_0001')
    lego_data.recording('b', pile='pile_0002', scale=.001)
    for number, parts in ((3, 3), (4, 4), (5, 5), (6, 9)):
        lego_data.pile(f'pile_000{number}', parts)
    (lego_data.root / 'collection-logs').mkdir()
    (lego_data.root / 'collection-logs/simple.jsonl').write_text(json.dumps(dict(pile='pile_0003', success=False)) + '\n')
    lego_data.view()
    run(monkeypatch, lego_data.root, 'reserve', '--count', 2, '--most-pieces', 5)
    monkeypatch.setattr(publish_sft_view, 'render', lambda root, names: {})
    return lego_data


def test_only_untouched_small_piles_are_reserved(reserved, monkeypatch):
    assert set(report_of(reserved)['validation_piles']) == {'pile_0004', 'pile_0005'}
    with pytest.raises(SystemExit, match='only 0 untouched'):
        run(monkeypatch, reserved.root, 'reserve', '--count', 1, '--most-pieces', 5)
    with pytest.raises(ValueError, match='already recorded'):
        reserve_validation(report_of(reserved), {'pile_0001': report_of(reserved)['recordings']['a']['pile_sha256']})


def test_recordings_on_reserved_piles_never_train(reserved, monkeypatch, capsys):
    reserved.recording('v1', pile='pile_0004', parts=4, scale=.001)
    reserved.recording('v2', pile='pile_0004', parts=4, phrase='push', scale=.002)
    reserved.recording('t', pile='pile_0003', parts=3, scale=.002)
    publish_sft_view.update(reserved.root)
    assert split(reserved) == ({'a', 'b', 't'}, {'v1', 'v2'})
    assert publish_sft_view.validation_counts(report_of(reserved)) == {'grasp': 1, 'push': 1}
    run(monkeypatch, reserved.root, 'close')
    before = SftView(reserved.root / 'sft/revisions' / current(reserved.root / 'sft')).held_digest
    reserved.recording('late', pile='pile_0005', parts=5, scale=.001)
    reserved.recording('t2', pile='pile_0003', parts=3, scale=.0015)
    capsys.readouterr()
    publish_sft_view.update(reserved.root)
    assert json.loads(capsys.readouterr().out)['waiting_validation'] == {'grasp': 1}
    assert split(reserved) == ({'a', 'b', 't', 't2'}, {'v1', 'v2'})
    assert SftView(reserved.root / 'sft/revisions' / current(reserved.root / 'sft')).held_digest == before


def test_held_back_commands_are_counted_and_join_later(reserved, capsys):
    reserved.recording('g', pile='pile_0003', parts=3, scale=.002)
    reserved.recording('p', pile='pile_0003', parts=3, phrase='push', scale=.0015)
    capsys.readouterr()
    assert publish_sft_view.update(reserved.root, hold=['push']) == {}
    assert json.loads(capsys.readouterr().out)['held_back'] == {'push': 1} and split(reserved)[0] == {'a', 'b', 'g'}
    reserved.recording('v', pile='pile_0004', parts=4, scale=.001)
    capsys.readouterr()
    publish_sft_view.update(reserved.root, only=['pile_0004/traj_v'])
    assert json.loads(capsys.readouterr().out)['held_back'] == {'push': 1} and split(reserved) == ({'a', 'b', 'g'}, {'v'})
    publish_sft_view.update(reserved.root)
    assert split(reserved)[0] == {'a', 'b', 'g', 'p'}


def test_piles_picked_during_a_run_wait_for_the_set_to_open(reserved, monkeypatch, capsys):
    import correct_sft_view
    run(monkeypatch, reserved.root, 'close')
    before = report_of(reserved)
    run(monkeypatch, reserved.root, 'reserve', '--next', '--count', 1, '--fewest-pieces', 6, '--most-pieces', 20)
    assert report_of(reserved) == before  # A running trainer sees the same view.
    names, hashes = collect.reserved_piles(reserved.root)
    assert 'pile_0006' in names and 'pile_0006' in collect.validation_piles(reserved.root) and collect.validation_piles(reserved.root)['pile_0006'] in hashes
    with pytest.raises(SystemExit, match='only 0 untouched'):
        run(monkeypatch, reserved.root, 'reserve', '--next', '--count', 1, '--fewest-pieces', 6, '--most-pieces', 20)
    reserved.recording('d', pile='pile_0006', parts=9, scale=.001)
    capsys.readouterr()
    publish_sft_view.update(reserved.root)
    assert json.loads(capsys.readouterr().out)['waiting_validation'] == {'grasp': 1} and 'd' not in report_of(reserved)['recordings']
    monkeypatch.setattr(correct_sft_view.subprocess, 'check_output', lambda *_, **__: '')
    monkeypatch.setattr(sys, 'argv', ['correct_sft_view.py', str(reserved.root), '--validation', 'open'])
    correct_sft_view.main()
    assert not (reserved.root / 'sft/next_validation_piles.json').exists()
    publish_sft_view.update(reserved.root)
    assert 'd' in split(reserved)[1]


def test_named_sets_stay_out_of_training_and_apart_until_their_turn(reserved, monkeypatch):
    root = reserved.root
    before = report_of(reserved)
    run(monkeypatch, root, 'hold', '--set', 'later', '--count', 1, '--fewest-pieces', 6, '--most-pieces', 20)
    assert report_of(reserved) == before and list(held_sets(root / 'sft')) == ['later'] and list(held_sets(root / 'sft')['later']) == ['pile_0006']
    with pytest.raises(SystemExit, match='only 0 untouched'):
        run(monkeypatch, root, 'hold', '--set', 'another', '--count', 1, '--fewest-pieces', 6, '--most-pieces', 20)
    assert 'pile_0006' in collect.reserved_piles(root)[0]
    assert 'pile_0006' not in collect.validation_piles(root) and list(collect.validation_piles(root, 'later')) == ['pile_0006']
    with pytest.raises(SystemExit, match='no held set'):
        collect.validation_piles(root, 'missing')
    # A recovery lies on the pile where its rollout started, so the same rule keeps it out.
    reserved.recording('recovery', pile='pile_0006', parts=9, scale=.001, prefix_ticks=100, prefix_sha256='1' * 64, takeover=dict(kind='stall', tick=100))
    report = report_of(reserved)
    assert WAITING in add_new(report, root / 'trajectories')['recovery'] and 'recovery' not in report['recordings']
    run(monkeypatch, root, 'next', '--set', 'later')
    assert held_sets(root / 'sft') == {} and list(next_validation_piles(root / 'sft')) == ['pile_0006']
    assert 'pile_0006' in collect.reserved_piles(root)[0]


def test_a_retired_set_trains_as_whole_piles_and_never_validates_again(reserved, monkeypatch, capsys):
    import correct_sft_view
    root = reserved.root
    for name, pile, parts in (('v1', 'pile_0004', 4), ('v2', 'pile_0004', 4), ('w', 'pile_0005', 5)):
        reserved.recording(name, pile=pile, parts=parts, scale=.001 if name != 'v2' else .002)
    publish_sft_view.update(root)
    run(monkeypatch, root, 'close')
    monkeypatch.setattr(correct_sft_view.subprocess, 'check_output', lambda *_, **__: '')

    def correct(*args):
        monkeypatch.setattr(sys, 'argv', ['correct_sft_view.py', str(root), *args])
        correct_sft_view.main()

    old = report_of(reserved)
    for wrong in ('pile_0001', 'pile_0099'):
        with pytest.raises(ValueError, match='not a validation pile'):
            correct('--retire', wrong)
    assert report_of(reserved) == old
    correct('--retire', 'pile_0004')
    report = report_of(reserved)
    assert split(reserved) == ({'a', 'b', 'v1', 'v2'}, {'w'}) and set(report['validation_piles']) == {'pile_0005'}
    assert report['retired_validation_piles'] == {'pile_0004': old['validation_piles']['pile_0004']} and report['segments'] == old['segments']
    assert 'pile_0004' not in collect.reserved_piles(root)[0]
    # Later recordings on it simply train, even while the validation set is open.
    correct('--validation', 'open')
    reserved.recording('v3', pile='pile_0004', parts=4, scale=.0015)
    publish_sft_view.update(root)
    assert 'v3' in split(reserved)[0]
    report = report_of(reserved)
    report['recordings'] = {name: row for name, row in report['recordings'].items() if not name.startswith('v')}
    with pytest.raises(ValueError, match='once validation'):
        reserve_validation(report, report['retired_validation_piles'])
    correct('--retire', 'all')
    assert split(reserved)[1] == set() and set(report_of(reserved)['retired_validation_piles']) == {'pile_0004', 'pile_0005'}


def test_new_piles_can_be_held_before_they_arrive(reserved, monkeypatch, tmp_path):
    root, folder = reserved.root, tmp_path / 'made'
    for name, body in (('pile_0100', '{"plan": [1]}'), ('pile_0101', '{"plan": [2]}')):
        (folder / name).mkdir(parents=True)
        (folder / name / 'pile.json').write_text(body)
    run(monkeypatch, root, 'hold', '--set', 'simple-1', '--from', folder, '--piles', 'pile_0100')
    assert list(held_sets(root / 'sft')['simple-1']) == ['pile_0100'] and 'pile_0100' in collect.reserved_piles(root)[0]
    with pytest.raises(SystemExit, match='already in the data or held'):
        run(monkeypatch, root, 'hold', '--set', 'simple-2', '--from', folder)
    run(monkeypatch, root, 'hold', '--set', 'simple-2', '--from', folder, '--piles', 'pile_0101')
    (folder / 'pile_0102').mkdir()
    (folder / 'pile_0102/pile.json').write_bytes((root / 'piles/pile_0001/pile.json').read_bytes())  # A copy of an existing pile under a new name.
    with pytest.raises(SystemExit, match='already in the data or held'):
        run(monkeypatch, root, 'hold', '--set', 'simple-2', '--from', folder, '--piles', 'pile_0102')
    assert {name: len(piles) for name, piles in held_sets(root / 'sft').items()} == {'simple-1': 1, 'simple-2': 1}


def test_the_render_check_accepts_validation_recordings_and_training_does_not(reserved):
    from so101.control_model.dense_render_request import Admission
    reserved.recording('v1', pile='pile_0004', parts=4, scale=.001)
    publish_sft_view.update(reserved.root)
    view = SftView(reserved.root / 'sft/revisions' / current(reserved.root / 'sft'))
    held, train = (publish_sft_view.middle_window(view, name) for name in ('v1', 'a'))
    with pytest.raises(ValueError, match='not a training segment'):
        Admission(view.root).check(held)
    Admission(view.root).check(train)
    for request in (held, train):
        Admission(view.root, validation=True).check(request)


def test_a_view_that_trains_on_a_held_out_pile_does_not_open(reserved):
    reserved.recording('v1', pile='pile_0004', parts=4, scale=.001)
    report = report_of(reserved)
    add_new(report, reserved.root / 'trajectories')
    key, = [k for k in report['validation_segments'] if k.startswith('pile_0004/')]
    report['validation_segments'].remove(key)
    report['train_segments'].append(key)
    with pytest.raises(ValueError, match='held-out pile'):
        publish(reserved.root / 'sft', report)


def test_collector_uses_reserved_piles_only_when_asked(reserved, monkeypatch):
    class Pile:
        def __init__(self, folder):
            self.sha256 = validation_piles.digest((folder / 'pile.json').read_bytes())
            self.poses = json.loads((folder / 'pile.json').read_text())['plan']

    monkeypatch.setattr(collect, 'load_pile', Pile)
    assert collect.usable_piles(reserved.root, None) == ['pile_0001', 'pile_0002', 'pile_0003', 'pile_0006']
    with pytest.raises(SystemExit, match='reserved'):
        collect.usable_piles(reserved.root, ['pile_0004'])
    assert collect.usable_piles(reserved.root, None, validation=True) == ['pile_0004', 'pile_0005']
    with pytest.raises(SystemExit, match='not reserved'):
        collect.usable_piles(reserved.root, ['pile_0001'], validation=True)
    run(monkeypatch, reserved.root, 'close')  # They may still be recorded on; the publisher holds the results back.
    assert collect.usable_piles(reserved.root, None, validation=True) == ['pile_0004', 'pile_0005']
    assert 'pile_0004' not in collect.usable_piles(reserved.root, None)


def test_windows_of_one_recording_do_not_overlap_and_keep_the_middle():
    frames = [*range(3, 120), *range(300, 520)]
    for middle in (0, 100, len(frames) // 2, len(frames) - 1):
        chosen = spread(frames, middle)
        picked = [frames[i] for i in chosen]
        assert middle in chosen and len(chosen) == 4 and min(b - a for a, b in zip(picked, picked[1:])) >= 50
    assert spread(list(range(40)), 20) == [20]
    assert spread(list(range(56))) == [0, 50] and spread(list(range(400))) == [0, 100, 250, 350]


def test_commands_count_equally_in_the_score():
    rows = [dict(loss=1., action_loss=x) for x in (.1, .1, .1, .5)]
    result = summarize(rows, ['place', 'place', 'place', 'view'])
    assert result['score'] == pytest.approx(.3) and result['components']['action_loss'] == pytest.approx(.2)
    assert result['by_command']['place']['n'] == 3
