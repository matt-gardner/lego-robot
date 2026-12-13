import pytest

from so101.review_piles import compare_states

SAVED = {"qpos": [0., 1., 2.], "qvel": [0., 0.], "time": 5.106}


def test_exact_replay_reproduces():
    assert compare_states(SAVED, dict(SAVED))["reproduced"]


@pytest.mark.parametrize("replayed, reason", [
    ({**SAVED, "qpos": [0., 1., 2.01]}, "qpos differs"),
    ({**SAVED, "time": 6.1}, "settle time differs"),
    ({**SAVED, "qpos": [0., 1.]}, "qpos shape differs"),
])
def test_divergent_replay_is_a_mismatch(replayed, reason):
    result = compare_states(SAVED, replayed)
    assert not result["reproduced"]
    assert reason in result["reason"]
