"""One-off edits for the depth setting; each must match exactly once."""
from pathlib import Path

R = Path('/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask')


def change(name, pairs):
    path = R / name
    text = path.read_text()
    for old, new, count in pairs:
        assert text.count(old) == count, (name, text.count(old), old[:80])
        text = text.replace(old, new)
    path.write_text(text)


change('src/so101/train_entity_sim.py', [
    ('window_seeds=None, sample_actions=False, inputs_only=False, loss_scale=1.,\n):', 'window_seeds=None, sample_actions=False, inputs_only=False, loss_scale=1., depth=DEPTH,\n):', 1),
    ('                action_coefficient, box_coefficient, offscreen_center_coefficient,\n                normalizers,\n            )', '                action_coefficient, box_coefficient, offscreen_center_coefficient,\n                normalizers, depth,\n            )', 1),
    ('    return supervised_loss_terms(\n        outputs, batch, input_entity_mask, device, action_coefficient,\n        box_coefficient, offscreen_center_coefficient,\n    ), input', '    return supervised_loss_terms(\n        outputs, batch, input_entity_mask, device, action_coefficient,\n        box_coefficient, offscreen_center_coefficient, depth=depth,\n    ), input', 1),
    ('def supervised_batch_losses(', 'DEPTH = 1., 1.  # Where the depth loss turns from quadratic to linear, in log depth (.02 is 2%), and its weight. Scoring always uses these, so that runs compare.\n\n\ndef supervised_batch_losses(', 1),
    ('    box_coefficient, offscreen_center_coefficient, normalizers=None,\n):', '    box_coefficient, offscreen_center_coefficient, normalizers=None, depth=DEPTH,\n):', 1),
    ('            predicted_log_depth[depth_mask], future_depth.log()[depth_mask],\n', '            predicted_log_depth[depth_mask], future_depth.log()[depth_mask], beta=depth[0],\n', 1),
    ('            + depth_loss + .1 * visibility_loss)', '            + depth[1] * depth_loss + .1 * visibility_loss)', 1),
    ('    box_to_base: float = 0.,\n', '    box_to_base: float = 0.,\n    depth_beta: float = DEPTH[0],\n    depth_weight: float = DEPTH[1],\n', 1),
    ('    if not (0 <= box_to_base and', '    if not (depth_beta > 0 and depth_weight >= 0):\n        raise ValueError("depth_beta is above 0, depth_weight at least 0")\n    if not (0 <= box_to_base and', 1),
    ('"off_path": 0., "box_to_base": 0., ', '"off_path": 0., "box_to_base": 0., "depth_beta": DEPTH[0], "depth_weight": DEPTH[1], ', 1),
    ('            "box_to_base": box_to_base, "hide_past"', '            "box_to_base": box_to_base, "depth_beta": depth_beta, "depth_weight": depth_weight, "hide_past"', 1),
    ('            accumulate_gradients=accumulate,\n        )', '            accumulate_gradients=accumulate, depth=(depth_beta, depth_weight),\n        )', 1),
    ('loss_scale=corrections_weight if in_parts else 1.)', 'loss_scale=corrections_weight if in_parts else 1., depth=(depth_beta, depth_weight))', 1),
    ('    parser.add_argument("--box-to-base", type=float', '    parser.add_argument("--depth-beta", type=float, default=DEPTH[0], help="Error in log depth beyond which the depth loss is linear; at 1 an error of 9%% hardly counts, .02 is what the box uses")\n    parser.add_argument("--depth-weight", type=float, default=DEPTH[1], help="Weight of the depth loss")\n    parser.add_argument("--box-to-base", type=float', 1),
    ('        box_to_base=args.box_to_base, ', '        box_to_base=args.box_to_base, depth_beta=args.depth_beta, depth_weight=args.depth_weight, ', 1),
])
change('src/so101/control_model/rolling_native_admission.py', [("'box_to_base','hide_past'", "'box_to_base','depth_beta','depth_weight','hide_past'", 1)])
change('scripts/stage_rolling_continuation.py', [
    ("    parser.add_argument('--box-to-base', type=float", "    parser.add_argument('--depth-beta', type=float, help='error in log depth beyond which the depth loss is linear, from here on')\n    parser.add_argument('--depth-weight', type=float, help='its weight')\n    parser.add_argument('--box-to-base', type=float", 1),
    ("    settings = {'--box-to-base': args.box_to_base, ", "    settings = {'--box-to-base': args.box_to_base, '--depth-beta': args.depth_beta, '--depth-weight': args.depth_weight, ", 1),
])
change('tests/test_train_entity_sim.py', [('def test_execution_mode_change_on_resume_is_recorded_without_rewriting_updates():', '''def test_the_depth_loss_bites_at_small_errors_only_if_asked():
    shape = (2, 3, 1)
    log_depth = torch.tensor(.1).log() + torch.tensor([.09, -.09, .01, 0., 0., 0.]).reshape(shape)
    batch = dict(action_is_pad=torch.zeros(2, 3, dtype=torch.bool), future_visibility=torch.zeros(shape), future_center_valid=torch.zeros(shape),
                 future_box=torch.zeros(*shape, 5), future_depth_m=torch.full(shape, .1), future_depth_valid=torch.ones(shape))
    mask, found = torch.ones(2, 1, dtype=torch.bool), {}
    for depth in (None, (1., 1.), (.02, 1.), (.02, .5)):
        for parts in (False, True):
            guess = log_depth.clone().requires_grad_()
            options = {} if depth is None else dict(depth=depth)
            total = trainer.supervised_loss_terms((torch.zeros(*shape[:2], 6), torch.zeros(*shape, 5), guess, torch.zeros(shape), None), batch, mask, "cpu", 1., 1., .1,
                                                  trainer.supervised_loss_normalizers(batch, mask, "cpu") if parts else None, **options)
            total["loss"].backward()
            found[depth, parts] = float(total["depth_loss"]), guess.grad.flatten() * 6
    for parts in (False, True):
        torch.testing.assert_close(found[None, parts][1], found[(1., 1.), parts][1])
        torch.testing.assert_close(found[None, parts][1], torch.tensor([.09, -.09, .01, 0., 0., 0.]), atol=1e-6, rtol=0)
        torch.testing.assert_close(found[(.02, 1.), parts][1], torch.tensor([1., -1., .5, 0., 0., 0.]), atol=1e-4, rtol=0)
        torch.testing.assert_close(found[(.02, .5), parts][1], found[(.02, 1.), parts][1] / 2)
        assert found[(.02, 1.), parts][0] == pytest.approx((2 * (.09 - .01) + .01 ** 2 / .04) / 6, abs=1e-5)


def test_execution_mode_change_on_resume_is_recorded_without_rewriting_updates():''', 1)])
print('changed')
