"""Repeating logged attempts to compare engine builds."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import collect_trajectories as collector
import repeat_attempts


def test_only_finished_attempts_of_the_asked_build_are_repeated(tmp_path):
    rows = [dict(seed=1, command='grasp', success=True, pieces=80, finished='2026-12-23T18:00:00Z'),
            dict(seed=2, command='grasp', success=False, pieces=80, finished='2026-12-23T19:00:00Z', engine_sha256='0728'),
            dict(seed=3, command='grasp', success=None, pieces=80, finished='2026-12-23T19:00:00Z'),
            dict(seed=4, command='push', success=True, pieces=80, finished='2026-12-23T19:00:00Z'),
            dict(seed=5, command='grasp', success=False, pieces=20, finished='2026-12-23T19:00:00Z')]
    log = tmp_path / 'log.jsonl'
    log.write_text('\n'.join(map(json.dumps, rows)))
    seeds = lambda *args: [row['seed'] for row in repeat_attempts.logged(log, *args)]
    assert seeds('none', 'grasp') == [1, 5]
    assert seeds('none', 'grasp', '2026-12-23T18:30:00Z') == [5]
    assert seeds('none', 'grasp', '', 70) == [1]
    assert seeds('07', 'grasp') == [2]


def test_a_repeat_counts_only_in_the_same_scene_and_saves_nothing(monkeypatch):
    placement = dict(target_azimuth_rad=.1, target_radius_m=.2, pile_turn_rad=.3)

    def attempt(data, out, pile, command, cell, used, seed):
        collector.record('arm', 'pile', 'scene', command, 7, {}, placement, {})
        raise AssertionError('a repeated attempt must not go on to saving')

    monkeypatch.setattr(collector, 'attempt', attempt)
    original = collector.record
    record = lambda *args: (dict(success=True), {}, dict(slip_mm=0.))
    row = dict(placement, pile='pile_1', command='grasp', cell=[0, 0], seed=5, target=7)
    assert repeat_attempts.repeat(None, row, record) == (True, dict(slip_mm=0.))
    assert repeat_attempts.repeat(None, dict(row, target=8), record) is None
    assert repeat_attempts.repeat(None, dict(row, pile_turn_rad=.4), record) is None
    assert collector.record is original
