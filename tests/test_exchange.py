"""Messages must survive a shared folder that now and then answers wrongly."""
from pathlib import Path

import numpy as np
import pytest

from so101 import exchange


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(exchange.time, 'sleep', lambda _: None)


def failing(monkeypatch, name, times, done):
    """Make a ``Path`` method report "no such file" the first ``times``, after having done its work or not."""
    real, calls = getattr(Path, name), []

    def method(self, *rest, **options):
        calls.append(self)
        if len(calls) <= times:
            if done:
                real(self, *rest, **options)
            raise FileNotFoundError(2, 'No such file or directory', str(self))
        return real(self, *rest, **options)

    monkeypatch.setattr(Path, name, method)
    return calls


@pytest.mark.parametrize('name', ('rename', 'unlink'))
@pytest.mark.parametrize('done', (True, False))
def test_a_step_that_reports_a_missing_file_costs_nothing(tmp_path, monkeypatch, name, done):
    calls = failing(monkeypatch, name, 1, done)
    exchange.send(tmp_path, 'seen-7-169', dict(episode='a'), joints=np.arange(6.))
    info, arrays = exchange.receive(tmp_path, 'seen-7-169')
    assert info == dict(episode='a') and (arrays['joints'] == np.arange(6.)).all()
    assert len(calls) == (1 if done else 2) and not list(tmp_path.iterdir())


def test_a_lasting_failure_is_still_reported(tmp_path, monkeypatch):
    calls = failing(monkeypatch, 'rename', 1000, False)
    with pytest.raises(FileNotFoundError):
        exchange.send(tmp_path, 'act-0-0')
    assert len(calls) == exchange.TRIES


def test_a_message_that_cannot_be_read_yet_is_read_again(tmp_path, monkeypatch):
    exchange.send(tmp_path, 'act-0-0', dict(a=1))
    real, calls = np.load, []

    def load(*rest, **options):
        calls.append(1)
        if len(calls) == 1:
            raise OSError(5, 'Input/output error')
        return real(*rest, **options)

    monkeypatch.setattr(exchange.np, 'load', load)
    assert exchange.receive(tmp_path, 'act-0-0')[0] == dict(a=1) and len(calls) == 2
