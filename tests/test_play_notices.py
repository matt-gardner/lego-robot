"""Each simulation that ends on the play page is told to the Dockyard session once."""
import json

import pytest

pytest.importorskip('scipy')

from so101.play import notices
from test_play import FakePiles, FakePhysics, finished
from so101.play.server import Play


@pytest.fixture
def play(tmp_path):
    (tmp_path / 'plays').mkdir()
    play = Play(FakePiles(), tmp_path / 'plays', tmp_path / 'robot.bin', FakePhysics(), tmp_path / 'notices')
    play.act('pile', dict(pile='pile_0001'))
    play.act('choose', dict(command='grasp', target=0, model='rl'))
    return play


def left(play):
    return [json.loads(path.read_text())['message'] for path in sorted(play.outbox.glob('[0-9]*.json'))]


def run_planner(play, *plans):
    play.physics.plans = list(plans)
    play.act('run', dict(planner=True))
    end = finished(play)
    play.runner.join()
    return end


def test_success_failure_and_no_way_each_leave_one_message(play):
    end = run_planner(play, dict(tried=1, done=True, found=True, why=None))
    message, = left(play)
    assert end['play'] in message and 'SUCCEEDED' in message and 'The planner was told to grasp piece 0 (Brick) on pile_0001' in message
    run_planner(play, dict(tried=1, done=True, found=False, why='no plan: no room for the hand'))
    assert sum('BROKEN OFF' in message and 'no room for the hand' in message for message in left(play)) == 1
    play.act('run', dict(planner=True))
    play.act('stop', {})
    finished(play)
    assert sum('FAILED' in message for message in left(play)) == 1 and len(left(play)) == 3


def test_a_full_disk_does_not_break_the_page(play, monkeypatch):
    monkeypatch.setattr(notices, 'leave', lambda *_: 1 / 0)
    assert run_planner(play, dict(tried=1, done=True, found=True, why=None))['ended']['success']


def test_the_same_number_until_accepted_and_numbers_only_grow(tmp_path):
    sent, answers = [], [503, 202, 202]

    def post(number, message):
        sent.append((number, message))
        return answers.pop(0)

    notices.leave(tmp_path, '20270101-000001-aa', 'first')
    notices.leave(tmp_path, '20270101-000002-aa', 'second')
    sender = notices.Sender(tmp_path, post)
    assert [sender.one(), sender.one()] == [503, 202]
    sender = notices.Sender(tmp_path, post)  # As after a new release.
    assert [sender.one(), sender.one()] == [202, None]
    assert sent == [(1, 'first'), (1, 'first'), (2, 'second')]


def test_credentials_leave_the_environment_and_only_the_known_address_is_used():
    env = dict(DOCKYARD_NOTICE_URL='https://elsewhere', DOCKYARD_NOTICE_TOKEN='a' * 43, NOTICE_PRODUCER_KEY_B64='eA==', PATH='/bin')
    secrets = notices.take_secrets(env)
    assert env == dict(PATH='/bin') and 'NOTICE_PRODUCER_KEY_B64' in secrets
    with pytest.raises(ValueError):
        notices.relay(secrets)
    assert notices.relay({}) is None
