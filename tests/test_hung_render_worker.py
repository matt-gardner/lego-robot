"""A render worker that hangs in the graphics driver is replaced, and what it owed is made by the new one."""
import time
from types import SimpleNamespace

import pytest

import so101.rollout_policy as rp


def worker(number, jobs, done, flag, *_):
    """In place of ``_render``: hangs at the picture called 'hang' while ``flag`` is there, and then for good."""
    while (job := jobs.get()) is not None:
        (key, asked), folder, look, _ = job
        if look.get('hang') and flag.exists():
            flag.unlink()
            time.sleep(1000)
        done.put(((key, asked), dict(made=look['n'], by=number), .01, (number, 1, 0, 1)))


@pytest.fixture
def renders(monkeypatch, tmp_path):
    (tmp_path / 'flag').touch()
    monkeypatch.setattr(rp, '_render', worker)
    monkeypatch.setattr(rp, 'HUNG_S', 1.)
    monkeypatch.setattr(rp, 'HUNG_FIRST_S', 30.)
    made = rp.Renders(2, tmp_path / 'flag', None)
    yield made
    for process in made.processes:
        process.kill()


def gather(renders, count, seconds=40):
    found, until = {}, time.time() + seconds
    while len(found) < count and time.time() < until:
        found.update(renders.ready(.05))
    return found


def test_nothing_is_lost_when_a_worker_hangs(renders, capfd):
    for slot, folder in enumerate('abab'):  # a: worker 0, b: worker 1
        renders.ask(slot, folder, dict(n=slot))
    assert len(gather(renders, 4)) == 4
    first = renders.processes[0].pid
    renders.ask(0, 'a', dict(n=10, hang=True))
    renders.ask(2, 'a', dict(n=12))
    renders.ask(1, 'b', dict(n=11))
    assert renders.owing() == {0: 2, 1: 1}
    found = gather(renders, 3)
    assert {slot: row['made'] for slot, row in found.items()} == {0: 10, 1: 11, 2: 12}
    assert renders.replaced == 1 and renders.processes[0].pid != first and renders.pending == 0 and not renders.open
    assert 'RENDER WORKER 0 HUNG' in capfd.readouterr().out


def test_a_picture_made_twice_counts_once(renders):
    renders.ask(0, 'a', dict(n=1))
    gather(renders, 1)
    renders.done.put(((0, 1), dict(made='old'), .01, (0, 1, 0, 1)))  # Late, from the worker that was replaced.
    renders.ask(0, 'a', dict(n=2))
    assert gather(renders, 1)[0]['made'] == 2 and renders.pending == 0


def test_an_idle_worker_and_a_busy_caller_are_no_hang(renders, monkeypatch):
    renders.ask(0, 'a', dict(n=1))
    gather(renders, 1)
    time.sleep(1.3)
    assert renders.ready() == [] and renders.replaced == 0  # It owes nothing.
    renders.ask(0, 'a', dict(n=2, hang=True))
    renders.looked -= 20  # As if the caller had been away.
    renders.last[0] -= 20
    assert renders.ready() == [] and renders.replaced == 0


def test_it_gives_up_when_they_hang_again_and_again(renders, monkeypatch):
    renders.ask(0, 'a', dict(n=1))
    gather(renders, 1)
    renders.replaced = rp.MOST_REPLACED
    renders.ask(0, 'a', dict(n=2, hang=True))
    with pytest.raises(RuntimeError, match='again and again'):
        gather(renders, 1)


def test_the_log_says_who_owes_an_answer(monkeypatch, capfd):
    monkeypatch.setattr(rp, 'STILL_S', .05)
    class Client:
        waiting = {0: 1}
        answers, begin = lambda self: [], lambda self, *a: None
    client = Client()
    still = SimpleNamespace(ready=lambda wait: [], open={}, owing=dict, busy=0.)
    steps = rp.play_steps([rp.Episode('e0', 's', 1)], {}, [(client, dict(slots=1))], None, still, silence=.3)
    with pytest.raises(TimeoutError):
        for _ in steps:
            time.sleep(.01)
    out = capfd.readouterr().out
    assert 'PLAY STANDS STILL' in out and '1 for the play server' in out and 'e0' in out
