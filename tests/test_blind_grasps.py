"""Grasps that turn before the piece is seen teach the way there, not the turn."""
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from so101.control_model.blind_grasps import ROLL, first_good_frames, leave_out_the_roll, taught_joints
from test_seen_command import outputs_and_batch


def test_the_first_good_frame_is_when_the_piece_is_seen_or_else_when_the_jaws_close(tmp_path):
    one, two = tmp_path / 'one.json', tmp_path / 'two.json'
    one.write_text(json.dumps(dict(a=dict(blind=True, seen=40, closes=90), b=dict(blind=True, seen=None, closes=70), c=dict(blind=False, seen=None, closes=None))))
    two.write_text(json.dumps(dict(d=dict(blind=True, seen=5, closes=9))))
    assert first_good_frames([one, two]) == dict(a=40, b=70, d=5)
    two.write_text(json.dumps(dict(a=dict(blind=True, seen=41, closes=90))))
    with pytest.raises(ValueError):
        first_good_frames([one, two])
    two.write_text(json.dumps(dict(e=dict(blind=True, seen=None, closes=None))))
    with pytest.raises(ValueError):
        first_good_frames([two])


@pytest.mark.parametrize('offsets', (True, False))
def test_only_the_roll_of_a_blind_window_changes_and_it_stays_where_it_is(offsets):
    from so101.trajectory_data import decode_actions

    rng = np.random.default_rng(0)
    norm = dict(action_mean=rng.normal(size=6).astype(np.float32), action_std=rng.uniform(1, 2, 6).astype(np.float32), **(dict(offset_std=rng.uniform(1, 2, 6).astype(np.float32)) if offsets else {}))
    norm = {k: v.tolist() for k, v in norm.items()}
    make = lambda: dict(actions=torch.arange(300.).reshape(50, 6), history_action=torch.arange(24.).reshape(4, 6), future_center_valid=torch.ones(50, 4), future_box_known=torch.ones(50, 4))
    seen, blind = leave_out_the_roll(make(), False, norm), leave_out_the_roll(make(), True, norm)
    assert torch.equal(seen['actions'], make()['actions']) and seen['future_center_valid'].all() and bool(seen['roll_taught']) and not bool(blind['roll_taught'])
    others = [j for j in range(6) if j != ROLL]
    assert torch.equal(blind['actions'][:, others], make()['actions'][:, others]) and not blind['future_center_valid'].any() and not blind['future_box_known'].any()
    last = make()['history_action'][-1].numpy() * norm['action_std'] + norm['action_mean']
    assert np.allclose(decode_actions(blind['actions'].numpy(), last, norm)[:, ROLL], last[ROLL], atol=1e-4)


def test_the_split_score_of_grasps_is_what_the_stop_line_judges():
    from so101.control_model.dense_validation import by_view
    from so101.short_round import became_worse

    errors = np.zeros((4, 50, 6))
    errors[:, :, :5] = np.array([4., 1., 3., 9.])[:, None, None]
    errors[..., 5] = 100
    members = [dict(id='a', source_frame=10), dict(id='a:40', source_frame=40), dict(id='b:5', source_frame=5), dict(id='c', source_frame=1)]
    found = by_view(errors, members, ['grasp', 'grasp', 'grasp', 'push'], dict(a=40, b=None))
    assert found == dict(before=dict(n=2, arm_degrees=3.5), seen=dict(n=1, arm_degrees=1.))
    scores = lambda all_grasps, seen: dict(action_error=dict(arm_degrees=2., by_command=dict(grasp=dict(arm_degrees=all_grasps))), grasps_by_view=dict(seen=dict(arm_degrees=seen)))
    assert became_worse(scores(2., 1.), scores(4., 1.1), grasps=.25) is None and 'grasps' in became_worse(scores(2., 1.), scores(2., 1.3), grasps=.25)


def test_the_roll_of_a_blind_window_has_no_share_in_the_loss_also_in_parts():
    from so101.train_entity_sim import supervised_loss_normalizers, supervised_loss_terms

    outputs, batch = outputs_and_batch()
    batch['roll_taught'] = torch.tensor([True, False, True, False, False, True])
    used, terms = torch.ones(6, 2, dtype=torch.bool), (.02, .8, 1., 0., .1)
    loss = lambda o: supervised_loss_terms(o, batch, used, 'cpu', 1., 1., .1, depth=terms)
    whole, action = loss(outputs), outputs[0]
    count = taught_joints(batch, ~batch['action_is_pad'])
    assert int(count.sum()) == 6 * 50 * 6 - 3 * 50 and float(whole['action_loss']) == pytest.approx(float(action[count].mean()), rel=1e-5)
    for row, joint, counts in ((1, ROLL, False), (0, ROLL, True), (1, 0, True)):
        changed = action.clone()
        changed[row, :, joint] += 1
        assert bool(loss((changed, *outputs[1:]))['action_loss'] > whole['action_loss']) is counts
    from so101.control_model.mask_head import picture_weights
    total = dict(supervised_loss_normalizers(batch, used, 'cpu'), pictures=picture_weights(batch['target_mask'], 0.).sum())
    parts = [supervised_loss_terms(tuple(o if o is None else o[a:a + 2] for o in outputs), {k: v[a:a + 2] for k, v in batch.items()}, used[a:a + 2], 'cpu', 1., 1., .1, total, terms) for a in (0, 2, 4)]
    for name, value in whole.items():
        assert float(sum(part[name] for part in parts)) == pytest.approx(float(value), rel=1e-4), name
