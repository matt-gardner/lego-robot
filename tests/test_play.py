"""The play page's server: what it asks of the model, whom it lets answer, and what it makes of an attempt."""
import http.client
import json
import threading
import time

import numpy as np
import pytest

pytest.importorskip('scipy')
pytest.importorskip('PIL')

from so101.play import meshes
from so101.play.server import AWAY, LEARNING, Play, Refused, Worker, make_server, packed, unpacked
from so101.play.table import explain

FLAT = [0., 0., 0., 1., 0., 0., 0.]
TOKEN = 'secret'


class FakePhysics:
    """Two pieces; the first rises a millimetre a frame and the attempt succeeds after ``frames``."""

    def __init__(self, frames=30):
        self.frames, self.at, self.calls, self.stopped = frames, 0, [], False

    def state(self, **more):
        return dict(joints=[0.] * 6, arm=[FLAT] * 6, hand=FLAT, bodies=[[0., 0., self.at / 1000, 1., 0., 0., 0.], FLAT], running=True, time=self.at / 30, held=None, can_repeat=True, now={}) | more

    def ended(self, success, failure):
        return dict(success=success, failure=failure, command='grasp', target=0, goal=None, reason='because')

    def __call__(self, name, *args):
        self.calls.append(name)
        if name == 'begin':
            self.at = 0
        if name == 'step':
            self.at += 1
            return self.state(**(dict(ended=self.ended(True, None)) if self.at == self.frames else {}))
        if name == 'stop':
            return self.state(ended=self.ended(False, 'stopped'))
        if name in ('observation', 'still'):
            seen = np.full((1 if name == 'still' else 3, 6), float(self.at))
            return dict(first=self.at == 0, frame=self.at, command='grasp', target=0, goal=None), dict(joints=seen, since_joints=seen, body_poses=np.array([[FLAT, FLAT]]))
        if name == 'motion':
            return dict(time_s=np.arange(self.at + 1) / 30, arm_poses_xyz_wxyz=np.tile(FLAT, (self.at + 1, 6, 1)), body_poses_xyz_wxyz=np.tile(FLAT, (self.at + 1, 2, 1)))
        return self.state()


@pytest.fixture
def play(tmp_path):
    data = tmp_path / 'data'
    (data / 'piles').mkdir(parents=True)
    (data / 'piles.json').write_text(json.dumps([dict(pile='pile_0001', pieces=2, reach=2, walls=False)]))
    (data / 'piles/pile_0001.json').write_text(json.dumps(dict(pile='pile_0001', pile_sha256='a', recording='pile_0001/traj_1', walls=[], reach=2, parts=['p', 'p'], names=['Brick', 'Brick'], poses=[FLAT, FLAT])))
    (tmp_path / 'plays').mkdir()
    return Play(data, tmp_path / 'plays', FakePhysics())


def model(play, answers, stop):
    """A model's process that answers every job with what ``answers(info, arrays)`` gives."""
    def work():
        while not stop.is_set():
            job, _ = play.worker.next(.05)
            if job:
                info, arrays = unpacked(job)
                more, given = answers(info, arrays)
                play.worker.deliver(packed(dict(more, id=info['id']), given))
    play.worker.tell(dict(state='ready'))
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def finished(play):
    play.runner.join(20)
    assert not play.runner.is_alive()
    return next(event for event in reversed(play.events) if event['kind'] == 'ended')


def test_an_attempt_runs_is_judged_and_kept(play):
    asked, stop = [], threading.Event()

    def answers(info, arrays):
        asked.append(info)
        return {}, dict(targets=np.zeros((16, 6)), image_wrist=np.zeros((24, 32, 3), np.uint8), mask=np.ones((24, 32)), colors=np.array([[255, 0, 0], [0, 0, 255]], np.uint8))

    thread = model(play, answers, stop)
    play.act('pile', dict(pile='pile_0001'))
    play.act('choose', dict(command='grasp', target=0, model='rl'))
    play.act('run', {})
    end = finished(play)
    stop.set(), thread.join()
    assert end['ended']['success'] and end['error'] is None
    acts = [info for info in asked if info['kind'] == 'act']
    assert [info['first'] for info in acts] == [True, False]  # Fifteen frames for each of two answers.
    assert acts[0]['model'] == 'rl' and acts[0]['recording'] == 'pile_0001/traj_1' and acts[0]['episode'] == acts[1]['episode']
    frames = [event for event in play.events if event['kind'] == 'frame']
    assert len(frames) == 30 and list(frames[4]['moved']) == [0]  # Only what moved is sent.
    kept = play.replay(end['play'])
    assert len(kept['frames']) == 31 and len(kept['pictures']) == 2 and play.plays()[0]['success']
    assert play.picture(kept['pictures'][0]['name'], 'mask').startswith(b'\x89PNG')


def test_a_model_loaded_anew_is_told_the_whole_attempt(play):
    asked, stop = [], threading.Event()

    def answers(info, arrays):
        if info['kind'] == 'act':
            asked.append((info['first'], len(arrays['since_joints'])))
            if len(asked) == 2:
                return dict(restart=True), {}
        return {}, dict(targets=np.zeros((16, 6)))

    thread = model(play, answers, stop)
    play.act('pile', dict(pile='pile_0001'))
    play.act('choose', dict(command='grasp', target=0, model='best'))
    play.act('run', {})
    assert finished(play)['ended']['success']
    stop.set(), thread.join()
    assert asked == [(True, 3), (False, 3), (True, 6)]


def test_a_person_can_stop_while_the_model_is_silent(play):
    play.worker.tell(dict(state='waiting'))
    play.act('pile', dict(pile='pile_0001'))
    play.act('choose', dict(command='grasp', target=0, model='best'))
    play.act('run', {})
    with pytest.raises(Refused, match='still moving'):
        play.act('rest', {})
    play.act('stop', {})
    assert finished(play)['ended']['failure'] == 'stopped'


def test_nothing_runs_without_a_model(play):
    play.act('pile', dict(pile='pile_0001'))
    with pytest.raises(Refused, match='No model is connected'):
        play.act('run', {})
    play.worker.tell(dict(state='gallery', until='7:30 pm'))
    with pytest.raises(Refused, match='Gallery.*7:30 pm'):
        play.act('run', {})
    with pytest.raises(Refused):
        play.act('pile', dict(pile='pile_9999'))


def test_the_model_may_be_silent_for_long_only_while_it_learns():
    now = [0.]
    worker = Worker(lambda: now[0])
    assert worker.state()['state'] == 'away'
    worker.tell(dict(state='ready'))
    now[0] = AWAY + 1
    assert not worker.state()['usable']
    worker.tell(dict(state='waiting'))
    now[0] += LEARNING - 1
    assert worker.state()['usable']


def test_a_newer_job_replaces_one_that_waits_and_old_answers_are_ignored():
    worker, got = Worker(), []
    first = threading.Thread(target=lambda: got.append(worker.ask(dict(kind='look'), {}, lambda: True)))
    first.start()
    old = unpacked(worker.next(5)[0])[0]['id']
    assert unpacked(worker.next(5)[0])[0]['id'] == old  # Offered again until it is answered.
    second = threading.Thread(target=lambda: got.append(worker.ask(dict(kind='act'), {}, lambda: True)))
    second.start()
    first.join(5)
    assert got == [None]
    assert not worker.deliver(packed(dict(id=old), {}))
    assert worker.deliver(packed(dict(id=unpacked(worker.next(5)[0])[0]['id']), dict(targets=np.ones(2))))
    second.join(5)
    assert got[1][1]['targets'].tolist() == [1., 1.]


def test_only_the_token_opens_the_models_routes(play):
    server = make_server(play, TOKEN, '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
        connection.request(method, path, body, {name.replace('_', '-'): value for name, value in headers.items()})
        answer = connection.getresponse()
        return answer.status, answer.read()

    try:
        status = json.dumps(dict(state='ready'))
        for headers in ({}, dict(X_Play_Token='wrong')):
            assert call('GET', '/worker/next?wait=0', **headers)[0] == 403
            assert call('POST', '/worker/status', status, **headers)[0] == 403
            assert call('POST', '/worker/answer', b'', **headers)[0] == 403
        assert play.worker.state()['state'] == 'away'
        assert call('POST', '/worker/status', status, X_Play_Token=TOKEN)[0] == 200
        assert call('GET', '/worker/next?wait=0', X_Play_Token=TOKEN)[0] == 204
        assert call('POST', '/api/rest', '{}')[0] == 415  # What another site's form could send.
        assert call('POST', '/api/observation', '{}', Content_Type='application/json')[0] == 404
        assert call('GET', '/../server.py')[0] == 404
        assert call('GET', '/')[0] == 200
    finally:
        server.shutdown()
    unlocked = make_server(play, '', '127.0.0.1', 0)
    threading.Thread(target=unlocked.serve_forever, daemon=True).start()
    try:
        connection = http.client.HTTPConnection('127.0.0.1', unlocked.server_port, timeout=10)
        connection.request('GET', '/worker/next?wait=0', headers={'X-Play-Token': ''})
        assert connection.getresponse().status == 403  # No token on our side: nobody.
    finally:
        unlocked.shutdown()


def test_a_page_that_missed_something_is_told_so(play):
    for number in range(5):
        play.emit('state', number=number)
    assert [event['number'] for event in play.since(3, 0)] == [3, 4]
    assert play.since(99, 0) is None
    play.events.popleft()
    assert play.since(0, 0) is None and len(play.since(1, 0)) == 4
    began = time.monotonic()
    assert play.since(5, .1) == [] and time.monotonic() - began >= .09


def outcome(**more):
    return dict(success=False, failure='time limit', furthest='touched the piece', measured={}, progress=dict(most_lift_mm=0.)) | more


@pytest.mark.parametrize('command, result, words', [
    ('grasp', outcome(furthest='never touched the piece'), 'never touched'),
    ('grasp', outcome(progress=dict(most_lift_mm=4.)), 'only 4 mm'),
    ('grasp', outcome(progress=dict(most_lift_mm=30.)), 'did not hold it still'),
    ('place', outcome(progress=dict(most_lift_mm=30., final_goal_error_mm=42.)), '4.2 cm from the target'),
    ('place', outcome(progress=dict(most_lift_mm=30., final_goal_error_mm=4.)), 'did not lie still'),
    ('push', outcome(failure='pinched the piece instead of pushing it'), 'pinched'),
    ('view', outcome(failure='touched a piece'), 'must touch nothing'),
    ('grasp', outcome(failure='stopped'), 'You stopped it'),
    ('grasp', outcome(success=True, failure=None, measured=dict(rise_mm=31.)), '3.1 cm'),
])
def test_verdicts_in_plain_words(command, result, words):
    assert words in explain(command, result)


def test_part_meshes_are_closed_and_face_outward():
    pose = dict(xyz=[0., 0., 0.], quat=[1., 0., 0., 0.])
    cube = [[x, y, z] for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)]
    for shape, volume in ((dict(kind='box', half_extents_m=[.01, .02, .03]), 4.8e-5), (dict(kind='convex_hull', vertices_m=cube), 8e-6),
                          (dict(kind='cylinder', radius_m=.01, half_length_m=.01), 2e-6 * np.pi), (dict(kind='annular_tube', outer_radius_m=.01, inner_radius_m=.005, half_length_m=.01), 1.5e-6 * np.pi)):
        points, normals = meshes.part_mesh(json.dumps(dict(shapes=[dict(shape, pose=pose)])))
        a, b, c = points.reshape(-1, 3, 3).transpose(1, 0, 2)
        assert np.einsum('ij,ij->', a, np.cross(b, c)) / 6 == pytest.approx(volume, rel=.02)
        across = np.cross(b - a, c - a)
        assert (np.einsum('ij,ij->i', across, normals[::3]) > -1e-12).all()
