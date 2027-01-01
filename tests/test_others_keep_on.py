"""Two set makers go on while failed plays wait, and when they do not."""
import os
from pathlib import Path
import signal
import sys

for folder in ('scripts', 'experiments/planner_takeover'):
    sys.path.insert(0, str(Path(__file__).parents[1] / folder))

import loop_worker


def others(monkeypatch, tmp_path, told='', memory=5.):
    sent, ranks = {}, {}
    monkeypatch.setattr(loop_worker.Others, 'workers', staticmethod(lambda: [30, 10, 20]))
    monkeypatch.setattr(os, 'kill', lambda pid, what: sent.__setitem__(pid, what))
    monkeypatch.setattr(os, 'getpriority', lambda which, pid: 5)
    monkeypatch.setattr(os, 'setpriority', lambda which, pid, nice: ranks.__setitem__(pid, nice))
    monkeypatch.setattr(loop_worker, 'memory_gb', lambda: memory)
    monkeypatch.setattr(loop_worker, 'LOAD_LIMIT', tmp_path / 'limit.txt')
    (tmp_path / 'limit.txt').write_text(told)
    return loop_worker.Others(), sent, ranks


def test_two_go_on_behind_the_rest(monkeypatch, tmp_path):
    some, sent, ranks = others(monkeypatch, tmp_path)
    some.let(False, some.keep([]))
    assert sent == {10: signal.SIGCONT, 20: signal.SIGCONT, 30: signal.SIGSTOP} and ranks == {10: 10, 20: 10}
    some.let(True)
    assert set(sent.values()) == {signal.SIGCONT}


def test_late_first_answers_end_it_for_good(monkeypatch, tmp_path):
    some, *_ = others(monkeypatch, tmp_path)
    late = loop_worker.FIRST_BY + 1.
    assert some.keep([late] * 9) == 2  # Too few to judge.
    assert some.keep([late] * 10) == 0
    assert some.keep([5.] * 30) == 0


def test_pause_and_memory(monkeypatch, tmp_path):
    some, *_ = others(monkeypatch, tmp_path, told='10:00 SWAP: pause\n10:05 cores: 3\n')
    assert some.keep([]) == 0
    (tmp_path / 'limit.txt').write_text('10:00 SWAP: pause\n10:20 SWAP over\n')
    assert some.keep([]) == 2
    monkeypatch.setattr(loop_worker, 'memory_gb', lambda: 9.5)
    assert some.keep([]) == 0
