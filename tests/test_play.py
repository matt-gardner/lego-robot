"""The play page's server: what it asks of the model, what it makes of an attempt, and how it lies below the dashboard."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

pytest.importorskip('scipy')

from so101.play import forward, meshes
from so101.play.base import seen_from
from so101.play.folder import FolderBridge
from so101.play.server import AWAY, SILENCE, Physics, Play, Refused, Worker, make_server, packed, unpacked
from so101.play.table import explain

FLAT = [0., 0., 0., 1., 0., 0., 0.]


class FakePhysics:
    """Two pieces; the first rises a millimetre a frame and the attempt succeeds after ``frames``."""

    def __init__(self, frames=30, plans=()):
        """``plans``: what the planner says after each way it tried."""
        self.frames, self.at, self.calls, self.stopped = frames, 0, [], False
        self.interrupt, self.plans, self.base = threading.Event(), list(plans), [0., 0., 0.]

    def state(self, **more):
        return dict(joints=[0.] * 6, arm=[FLAT] * 6, hand=FLAT, bodies=[[0., 0., self.at / 1000, 1., 0., 0., 0.], FLAT], running=True, time=self.at / 30, held=None, can_repeat=True, now={}, base=self.base) | more

    def ended(self, success, failure):
        return dict(success=success, failure=failure, command='grasp', target=0, goal=None, reason='because')

    def __call__(self, name, *args):
        self.calls.append(name)
        if name == 'begin':
            self.at = 0
        if name == 'put':
            self.at = 0
        if name == 'fall':
            self.at += 1
            return self.state(running=self.at < 5 and not args[0])
        if name == 'stand':
            self.base = args[0]
        if name in ('step', 'follow'):
            self.at += 1
            return self.state(**(dict(ended=self.ended(True, None), running=False) if self.at == self.frames else {}))
        if name == 'plan':
            if self.plans:
                return self.plans.pop(0)
            assert self.interrupt.wait(5)  # A way that takes long, until the person stops it.
            return dict(tried=0, done=True, found=False, why=None)
        if name == 'stop':
            return self.state(ended=self.ended(False, 'stopped'))
        if name in ('observation', 'still'):
            seen = np.full((1 if name == 'still' else 3, 6), float(self.at))
            return dict(first=self.at == 0, frame=self.at, command='grasp', target=0, goal=None), dict(joints=seen, since_joints=seen, body_poses=np.array([[FLAT, FLAT]]))
        if name == 'motion':
            return dict(time_s=np.arange(self.at + 1) / 30, arm_poses_xyz_wxyz=np.tile(FLAT, (self.at + 1, 6, 1)), body_poses_xyz_wxyz=np.tile(FLAT, (self.at + 1, 2, 1)))
        return self.state()


class FakePiles:
    """One pile of two equal pieces."""

    all = {'pile_0001': {}}

    def rows(self):
        return [dict(pile='pile_0001', pieces=2, reach=2, walls=False)]

    def offers(self, name):
        return name in self.all

    def record(self, name):
        return dict(pile=name, pile_sha256='a', recording='pile_0001/traj_1', walls=[], parts=['p', 'p'], raw=dict(p=b'{}'), names=['Brick', 'Brick'], poses=[FLAT, FLAT])


@pytest.fixture
def play(tmp_path):
    (tmp_path / 'plays').mkdir()
    return Play(FakePiles(), tmp_path / 'plays', tmp_path / 'robot.bin', FakePhysics())


def model(play, answers, stop):
    """A model's process that answers every job with what ``answers(info, arrays)`` gives."""
    def work():
        while not stop.is_set():
            job, _ = play.worker.offer(.05)
            if job:
                info, arrays = unpacked(job[1])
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
    assert play.record['colors'] == ['#ff0000', '#0000ff']  # As in the model's pictures.
    assert play.newest['name'] in play.pictures
    kept = play.replay(end['play'])
    assert len(kept['frames']) == 31 and len(kept['pictures']) == 2 and play.plays()[0]['success']
    assert play.picture(kept['pictures'][0]['name'], 'mask').startswith(b'\x89PNG')


def test_the_planner_shows_the_way_it_found_without_any_model(play):
    play.act('pile', dict(pile='pile_0001'))
    play.act('choose', dict(command='grasp', target=0, model='rl'))
    play.physics.plans = [dict(tried=1, done=False, found=False, why='slipped'), dict(tried=2, done=True, found=True, why='slipped')]
    play.act('run', dict(planner=True))
    end = finished(play)
    assert end['ended']['success'] and [event['tried'] for event in play.events if event['kind'] == 'thinking'] == [0, 1]
    assert sum(event['kind'] == 'frame' for event in play.events) == 30 and 'observation' not in play.physics.calls
    row = play.plays()[0]
    assert (row['model'], row['weights']) == ('planner', None)
    assert not play.everything()['state']['running'] and play.everything()['state']['time'] > 0  # What a page opened now is told.


def test_a_planner_without_a_way_says_why_and_can_be_stopped(play):
    play.act('pile', dict(pile='pile_0001'))
    play.act('choose', dict(command='grasp', target=0, model='rl'))
    play.physics.plans = [dict(tried=1, done=True, found=False, why='no plan: no room for the hand')]
    play.act('run', dict(planner=True))
    end = finished(play)
    assert end['ended'] is None and end['error'] == 'The planner sees no way to do this: no room for the hand.' and not play.plays()
    play.act('run', dict(planner=True))
    play.act('stop', {})
    assert finished(play)['ended']['failure'] == 'stopped'


def test_a_dropped_piece_falls_before_everyones_eyes(play):
    play.act('pile', dict(pile='pile_0001'))
    before = play.count
    play.act('put', dict(piece=0, pose=FLAT))
    play.runner.join(5)
    told = play.since(before, 0)
    assert [event['kind'] for event in told] == ['begin'] + ['frame'] * 5 + ['ended'] and told[0]['falls'] and told[-1]['falls']
    assert [list(event['moved']) for event in told[1:-1]] == [[0]] * 5 and not told[-1]['state']['running']


def test_when_the_robot_moves_the_spot_stays_on_the_table(play):
    play.act('pile', dict(pile='pile_0001'))
    play.act('choose', dict(command='push', target=0, goal=[.3, .1], model='rl'))
    before = play.count
    play.act('stand', dict(base=[.3, 0., np.pi / 2]))  # Looking along y.
    told = play.since(before, 0)[0]
    np.testing.assert_allclose(told['chosen']['goal'], [.1, 0.], atol=1e-12)
    assert play.everything()['scene']['base'] == [.3, 0., np.pi / 2]


def test_poses_come_back_from_any_place_of_the_robot():
    rng = np.random.default_rng(0)
    poses = rng.normal(size=(20, 7))
    base = [.2, -.3, 2.]
    np.testing.assert_allclose(seen_from(base, seen_from(base, poses), back=True), poses, atol=1e-12)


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
    now[0] += SILENCE['waiting'] - 1
    assert worker.state()['usable']


def test_the_choices_say_which_model_they_are_now():
    worker = Worker()
    worker.tell(dict(state='ready', models=dict(rl=dict(note='night-1, step 750'), best=dict(note='round 7'), other=dict(note='x'))))
    worker.tell(dict(state='busy'))  # Saying nothing about them changes nothing.
    assert worker.state()['models'] == dict(rl='Newest, hardly tested (night-1, step 750)', best='Best tested (round 7)')
    worker.tell(dict(state='ready', models=dict(rl=dict(note='night-1, step 900'))))
    assert '900' in worker.state()['models']['rl']


def test_a_newer_job_replaces_one_that_waits_and_old_answers_are_ignored():
    worker, got = Worker(), []
    first = threading.Thread(target=lambda: got.append(worker.ask(dict(kind='look'), {}, lambda: True)))
    first.start()
    old = worker.offer(5)[0][0]
    assert worker.offer(5)[0][0] == old  # Offered again until it is answered.
    second = threading.Thread(target=lambda: got.append(worker.ask(dict(kind='act'), {}, lambda: True)))
    second.start()
    first.join(5)
    assert got == [None]
    assert not worker.deliver(packed(dict(id=old), {}))
    assert worker.deliver(packed(dict(id=worker.offer(5)[0][0]), dict(targets=np.ones(2))))
    second.join(5)
    assert got[1][1]['targets'].tolist() == [1., 1.]


def test_messages_go_through_a_folder(tmp_path):
    worker, got = Worker(), []
    bridge = FolderBridge(worker, tmp_path)
    (tmp_path / 'status.json').write_text(json.dumps(dict(state='ready')))
    bridge.step(0)
    assert worker.state()['state'] == 'ready' and json.loads((tmp_path / 'wanted.json').read_text())['idle_s'] < 5
    (tmp_path / 'answer-old.npz').write_bytes(b'left over')
    asking = threading.Thread(target=lambda: got.append(worker.ask(dict(kind='act'), dict(joints=np.ones(6)), lambda: True)))
    asking.start()
    bridge.step(5)
    job, = tmp_path.glob('job-*.npz')
    info, arrays = unpacked(job.read_bytes())
    assert job.name == f"job-{info['id']}.npz" and arrays['joints'].tolist() == [1.] * 6 and not (tmp_path / 'answer-old.npz').exists()
    (tmp_path / f"answer-{info['id']}.npz").write_bytes(packed(dict(id=info['id']), dict(targets=np.zeros((16, 6)))))
    bridge.step(0)
    asking.join(5)
    assert got[0][1]['targets'].shape == (16, 6)
    assert not list(tmp_path.glob('*.npz'))


def test_a_job_is_gone_before_its_answer_is(tmp_path, monkeypatch):
    """Otherwise the model's side sees a job without an answer for a moment and does it again."""
    worker, gone = Worker(), []
    bridge = FolderBridge(worker, tmp_path)
    asking = threading.Thread(target=lambda: worker.ask(dict(kind='act'), {}, lambda: True))
    asking.start()
    bridge.step(5)
    job, = tmp_path.glob('job-*.npz')
    ident = job.stem.removeprefix('job-')
    (tmp_path / f'answer-{ident}.npz').write_bytes(packed(dict(id=ident), {}))
    unlink = Path.unlink
    monkeypatch.setattr(Path, 'unlink', lambda path, **more: (gone.append(path.name), unlink(path, **more)))
    bridge.step(0)
    asking.join(5)
    assert gone == [f'job-{ident}.npz', f'answer-{ident}.npz']


def test_a_status_left_over_from_long_ago_connects_nobody(tmp_path):
    worker = Worker()
    (tmp_path / 'status.json').write_text(json.dumps(dict(state='ready')))
    os.utime(tmp_path / 'status.json', (1e9, 1e9))
    FolderBridge(worker, tmp_path).step(0)
    assert worker.state()['state'] == 'away'


def started(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{server.server_port}'


def call(url, body=None, **headers):
    try:
        with urlopen(Request(url, body, {name.replace('_', '-'): value for name, value in headers.items()}), timeout=10) as answer:
            return answer.status, answer.read()
    except HTTPError as error:
        return error.code, error.read()


def test_the_play_page_lies_below_a_dashboard_that_does_not_need_it(play):
    class Dashboard(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'dashboard ' + self.path.encode())

        def log_message(self, *_):
            pass

    page = make_server(play, port=0)
    started(page)
    forward.below(Dashboard, '/lego-robot', page.server_port)
    dashboard = ThreadingHTTPServer(('127.0.0.1', 0), Dashboard)
    url = started(dashboard)
    try:
        for base in ('', '/lego-robot'):  # Studio's router takes the base away.
            assert b'Try the robot' in call(f'{url}{base}/play/')[1]
            assert b'Try the robot' in call(f'{url}{base}/play')[1] or base == ''
            assert json.loads(call(f'{url}{base}/play/api/all')[1])['worker']['state'] == 'away'
        assert call(f'{url}/play/api/rest', b'{}', Content_Type='text/plain')[0] == 415  # What another site's form could send.
        assert call(f'{url}/play/api/observation', b'{}', Content_Type='application/json')[0] == 404
        assert call(f'{url}/play/../server.py')[0] == 404
        assert call(f'{url}/play/api/pile', b'{"pile": "pile_0001"}', Content_Type='application/json') == (200, b'{}')
        assert call(f'{url}/play/api/run', b'{}', Content_Type='application/json')[0] == 409
        assert call(f'{url}/review', b'{}', Content_Type='application/json')[0] == 501  # The dashboard itself still takes no POST.
        page.shutdown(), page.server_close()
        assert call(f'{url}/play/', Accept='text/html')[0] == 503
        assert call(f'{url}/review') == (200, b'dashboard /review')
    finally:
        dashboard.shutdown()


def test_a_page_that_missed_something_is_told_so(play):
    for number in range(5):
        play.emit('state', number=number)
    assert [event['number'] for event in play.since(3, 0)] == [3, 4]
    assert play.since(99, 0) is None
    play.events.popleft()
    assert play.since(0, 0) is None and len(play.since(1, 0)) == 4
    began = time.monotonic()
    assert play.since(5, .1) == [] and time.monotonic() - began >= .09


def test_physics_that_died_is_reported_before_it_is_replaced(monkeypatch):
    class Dead:
        def is_alive(self):
            return False

    class Pipe:
        def send(self, _):
            pass

        def recv(self):
            return 'done', 'fresh'

    physics = Physics(None, None)
    monkeypatch.setattr(physics, '_start', lambda: vars(physics).update(process=object(), pipe=Pipe()))
    physics.process = Dead()
    with pytest.raises(RuntimeError):
        physics('step')
    assert physics('load') == 'fresh'


def outcome(**more):
    return dict(success=False, failure='time limit', furthest='touched the piece', measured={}, progress=dict(most_lift_mm=0.)) | more


@pytest.mark.parametrize('command, result, words', [
    ('grasp', outcome(furthest='never touched the piece'), 'never touched'),
    ('grasp', outcome(progress=dict(most_lift_mm=4.)), 'only 4 mm'),
    ('grasp', outcome(progress=dict(most_lift_mm=30.)), 'did not hold it still'),
    ('place', outcome(progress=dict(most_lift_mm=30., final_goal_error_mm=42.)), '4.2 cm from the target'),
    ('place', outcome(progress=dict(most_lift_mm=30., final_goal_error_mm=4.)), 'did not lie still'),
    ('place', outcome(measured=dict(carried_along_mm=316.), progress=dict(most_lift_mm=30., final_goal_error_mm=4.)), 'carried another piece 32 cm along'),
    ('push', outcome(failure='pinched the piece instead of pushing it'), 'pinched'),
    ('view', outcome(failure='touched a piece'), 'must touch nothing'),
    ('grasp', outcome(failure='stopped'), 'You stopped it'),
    ('place', outcome(failure='stopped'), 'before anything could be measured'),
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
