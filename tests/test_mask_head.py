"""The mask of the told piece: its target, its loss, and that it changes nothing else."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from so101.control_model.mask_head import MaskTraining, attach_mask_head, mask_losses, mask_target, picture_weights, predicted_mask, share_now
from so101.train_entity_sim import save_training_state, supervised_loss_normalizers, supervised_loss_terms


def policy():
    torch.manual_seed(0)
    vlm = nn.Module()
    vlm.vision_model, vlm.text_model, vlm.connector = nn.Linear(6, 6), nn.Linear(10, 10), nn.Linear(6, 10)
    vlm.vision_model.config, vlm.text_model.config = SimpleNamespace(hidden_size=6), SimpleNamespace(hidden_size=10)
    expert = nn.Module()
    expert.vlm, expert.get_vlm_model, expert.expert_hidden_size = vlm, lambda: vlm, 12
    model = nn.Module()
    model.vlm_with_expert, model.action_out_proj = expert, nn.Linear(12, 3)
    whole = nn.Module()
    whole.model = model
    return whole


def run(whole, patches, action):
    vlm = whole.model.vlm_with_expert.vlm
    vlm.connector(patches)  # The real one also joins patches; the head only needs its output's side.
    kept = whole.model.picture_features
    whole.model.picture_features = kept[0], kept[1][:, :64]
    return predicted_mask(whole.model, action)


def test_the_target_is_the_covered_share_of_each_predicted_pixel():
    masks = torch.zeros(2, 240, 320, dtype=torch.bool)
    masks[0, 5:10, 10:15] = True  # Two by two predicted pixels are five by five of the picture.
    target = mask_target(masks)
    assert target.shape == (2, 96, 128) and not target[1].any()
    assert target[0].sum() * 6.25 == pytest.approx(25)
    assert (target[0, 2:4, 4:6] == 1).all()


def test_the_loss_prefers_the_right_mask_and_is_finite_without_a_piece():
    masks = torch.zeros(2, 240, 320, dtype=torch.bool)
    masks[0, 50:100, 60:130] = True
    target = mask_target(masks)
    right, nothing = mask_losses((target - .5) * 20, target), mask_losses(torch.full_like(target, -10), target)
    everything = mask_losses(torch.full_like(target, 10), target)
    assert right.max() < .4 and right[0] < .01 and nothing[1] < .4
    assert nothing[0] > .9 and (everything > right).all() and everything.isfinite().all()


def test_pictures_with_the_piece_far_from_the_fingers_count_more_and_the_mean_stays_one():
    masks = torch.zeros(5, 240, 320, dtype=torch.bool)
    masks[0, 120:140, 150:170] = True  # Between the fingers.
    masks[1, 10:30, 10:40] = True  # Far away.
    masks[2, 100:240, 199:260] = True  # Large; only its edge is near.
    masks[3, 100:160, 202:260] = True  # Just too far.
    assert picture_weights(masks, 3.).tolist() == [1, 3, 1, 3, 1]  # The last one shows no piece.
    assert picture_weights(masks).tolist() == [1] * 5
    logits = torch.randn(5, 96, 128, generator=torch.Generator().manual_seed(0))
    batch = dict(target_mask=masks, action_is_pad=torch.zeros(5, 2, dtype=torch.bool), future_visibility=torch.ones(5, 2, 1), future_center_valid=torch.ones(5, 2, 1),
                 future_box=torch.zeros(5, 2, 1, 5), future_depth_m=torch.ones(5, 2, 1), future_depth_valid=torch.ones(5, 2, 1))
    outputs = torch.zeros(5, 2, 6), torch.zeros(5, 2, 1, 5), torch.zeros(5, 2, 1), torch.zeros(5, 2, 1), None, logits
    used = torch.ones(5, 1, dtype=torch.bool)
    whole = supervised_loss_terms(outputs, batch, used, 'cpu', 1., 1., .1, depth=(1., 1., 1., 3.))['mask_loss']
    errors = mask_losses(logits, mask_target(masks))
    assert whole == pytest.approx(float((errors * torch.tensor([1., 3, 1, 3, 1])).sum() / 9))
    assert supervised_loss_terms(outputs, batch, used, 'cpu', 1., 1., .1, depth=(1., 1., 1.))['mask_loss'] == pytest.approx(float(errors.mean()))
    # In parts, each divided by the sum of the whole batch, it is the same.
    total = dict(supervised_loss_normalizers(batch, used, 'cpu'), pictures=picture_weights(masks, 3.).sum())
    part = lambda a, b: supervised_loss_terms(tuple(o if o is None else o[a:b] for o in outputs), {k: v[a:b] for k, v in batch.items()}, used[a:b], 'cpu', 1., 1., .1, total, (1., 1., 1., 3.))['mask_loss']
    assert part(0, 2) + part(2, 5) == pytest.approx(float(whole))


def test_another_share_comes_in_evenly_and_can_be_lowered_while_running(tmp_path):
    ramp, file = dict(step=1000, before=.08), tmp_path / 'MASK_TO_BASE'
    assert share_now(5, .4) == .4
    assert [round(share_now(1000 + n, .4, ramp, file), 4) for n in (0, 50, 100, 900)] == [.08, .24, .4, .4]
    file.write_text('0.2\n')
    assert round(share_now(1300, .4, ramp, file), 4) == .2
    file.write_text('3')
    assert round(share_now(1300, .4, ramp, file), 4) == .4  # Never more than the run was given.


@pytest.mark.parametrize('share', [0, .5, 1])
def test_only_its_share_of_the_gradient_goes_into_the_model(share):
    whole = policy()
    attach_mask_head(whole)
    grown = []
    for used in (1, share):
        whole.model.mask_to_base = used
        action, patches = torch.ones(2, 5, 12, requires_grad=True), torch.randn(2, 1024, 6, generator=torch.Generator().manual_seed(1)).requires_grad_()
        out = run(whole, patches, action)
        assert out.shape == (2, 96, 128) and whole.model.picture_features is None
        out.square().sum().backward()
        grown.append((out.detach(), action.grad, patches.grad))
    (a, action, patches), (b, less_action, less_patches) = grown
    assert torch.equal(a, b) and action.abs().max() > 0 and patches.abs().max() > 0
    for full, less in ((action, less_action), (patches, less_patches)):
        assert less is None if not share else torch.allclose(less, share * full, rtol=1e-4)
    whole.model.mask_to_images = .25  # The picture's side can have a share of its own.
    again, seen = torch.ones(2, 5, 12, requires_grad=True), torch.randn(2, 1024, 6, generator=torch.Generator().manual_seed(1)).requires_grad_()
    run(whole, seen, again).square().sum().backward()
    assert torch.allclose(seen.grad, .25 * patches, rtol=1e-4) and (again.grad is None if not share else torch.allclose(again.grad, share * action, rtol=1e-4))


def test_a_saved_run_continues_and_the_other_weights_do_not_know_it(tmp_path):
    whole = policy()
    main = [name for name, _ in whole.named_parameters()]
    optimizer = torch.optim.AdamW(whole.parameters(), lr=.1)
    masks = MaskTraining(whole, .01, warmup=2)
    assert masks.share() == .01
    data = torch.randn(2, 1024, 6), torch.randn(2, 5, 12)

    def step(whole, masks):
        run(whole, *data).square().mean().backward()
        masks.step()
        masks.zero_grad()
    step(whole, masks)
    save_training_state(tmp_path / 's.pt', whole, optimizer, 1, masks=masks)
    saved = torch.load(tmp_path / 's.pt', weights_only=False)
    assert list(saved['model']) == main
    again = policy()
    other = MaskTraining(again, .01, saved['mask_head'], warmup=2)
    assert other.taken == 1
    step(whole, masks)
    step(again, other)
    for (name, a), b in zip(masks.own.items(), other.own.values(), strict=True):
        assert torch.equal(a, b), name


def test_it_can_learn_which_place_the_action_part_means():
    whole = policy()
    masks = MaskTraining(whole, 3e-3, warmup=1)
    patches = torch.randn(1, 1024, 6).expand(4, -1, -1)  # One picture; only the action part says which of four places.
    action = torch.eye(4, 12)[:, None].expand(-1, 5, -1) * 3
    truth = torch.zeros(4, 240, 320, dtype=torch.bool)
    for i in range(4):
        truth[i, 40 + 100 * (i // 2):90 + 100 * (i // 2), 40 + 150 * (i % 2):100 + 150 * (i % 2)] = True
    target = mask_target(truth)
    for _ in range(150):
        loss = mask_losses(run(whole, patches, action), target).mean()
        loss.backward()
        masks.step()
        masks.zero_grad()
    found = run(whole, patches, action).detach() > 0
    overlap = (found & (target > .5)).sum((1, 2)) / (found | (target > .5)).sum((1, 2))
    assert overlap.min() > .8, overlap
