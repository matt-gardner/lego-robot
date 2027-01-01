"""What an RL try sends is the same as before, and the whole plan is saved with it. CPU."""
import os
from types import SimpleNamespace as S

os.environ['DRY_TEST'] = '1'
import numpy as np


def test_the_whole_plan_hangs_on_what_is_sent():
    import rl_sft
    from so101.rollout_policy import ROWS, BatchPolicy
    rng = np.random.default_rng(0)
    limits = np.array([[-1.9, 1.9], [-1.7, 1.7], [-1.7, 1.7], [-1.6, 1.6], [-2.7, 2.8], [-.17, 1.7]])
    policy = S(normalization=dict(action_mean=[0.] * 6, action_std=[.1] * 6, state_mean=[0.] * 6, state_std=[.1] * 6, offset_mean=[0.] * 6, offset_std=[.1] * 6, actions='offsets from the last applied command'))
    chunk, last = rng.normal(size=(50, 6)).astype(np.float32), np.zeros(6)
    policy.normalization = rl_sft_normalization()
    new, old = rl_sft.Timed.targets(policy, chunk, last, limits), BatchPolicy.targets(policy, chunk, last, limits)
    assert new.shape == (ROWS, 6) and new.base.shape == (50, 6) and new.base.dtype.kind == 'f'
    np.testing.assert_array_equal(new, old)


def rl_sft_normalization():
    import json
    from pathlib import Path
    return json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/loop-1-fork-390/weights-1300-mean/metadata.json').read_text())['normalization']
