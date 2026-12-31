import json

from so101.loop_dashboard import loop_page


def test_the_newest_run_is_shown_and_a_round_played_again_counts_once(tmp_path):
    assert loop_page(tmp_path) == dict(run=None, rounds=[])
    (tmp_path / 'loop-1').mkdir()
    rows = [dict(round=1, plays=60), dict(round=2, plays=10), dict(round=2, plays=61, took_s=float('nan'))]
    (tmp_path / 'loop-1/plays.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n{"round": 3, "pl')  # The last line is being written.
    assert loop_page(tmp_path) == dict(run='loop-1', rounds=[dict(round=1, plays=60), dict(round=2, plays=61, took_s=None)])
