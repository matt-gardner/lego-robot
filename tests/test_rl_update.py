"""The learning step of RL: who teaches, exact probabilities, and a problem whose gradient is known."""
import copy
import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from so101.control_model.rl_update import Learner, Path, advantages, clipped_losses, current_log_probs, executed_log_prob, length_advantages, log_probs, policy_backward, sample_path


def test_only_mixed_groups_teach_and_an_error_is_no_outcome():
    values, mixed = advantages([[True] * 4, [False] * 4, [True, False, False, False], [True, None, False, None], [None] * 4])
    assert mixed == 2 and not values[0].any() and not values[1].any() and not values[4].any()
    assert values[2][0] == pytest.approx(math.sqrt(3)) and values[2].sum() == pytest.approx(0)
    assert values[3].tolist() == [1, 0, -1, 0]


class Follower(torch.nn.Module):
    """A tiny causal policy: every action step sees itself and the steps before it."""

    def __init__(self, seed=0, width=8):
        super().__init__()
        torch.manual_seed(seed)
        self.own, self.before = torch.nn.Linear(width + 1, width), torch.nn.Linear(width, width)

    def forward(self, latent, time):
        earlier = torch.cat((torch.zeros_like(latent[:, :1]), latent.cumsum(1)[:, :-1]), 1)
        return self.own(torch.cat((latent, time[:, None, None].expand(*latent.shape[:2], 1)), -1)) + self.before(earlier).tanh()


def test_the_ratio_is_exactly_one_before_the_first_change_and_rows_keep_their_own_noise():
    policy, steps = Follower(), torch.tensor([3, 5, 5])
    path = sample_path(policy, (6, 8), 4, .3, [7, 8, 9], 'cpu')
    alone = sample_path(policy, (6, 8), 4, .3, [8], 'cpu')
    assert torch.allclose(path.latents[:, 1:2], alone.latents, atol=1e-6)
    old = current_log_probs(policy, path, steps)
    _, ratios, found = policy_backward(policy, path, steps, old, torch.tensor([1., -1., 0.]), .2, 1.)
    assert (ratios == 1).all() and torch.equal(found, old)


def test_what_was_not_carried_out_does_not_count():
    policy = Follower()
    path, steps = sample_path(policy, (6, 8), 4, .3, [1, 2], 'cpu'), torch.tensor([2, 4])
    before = current_log_probs(policy, path, steps)
    later = path.latents.clone()
    later[:, 0, 2:] += 5
    later[:, 1, 4:] -= 5
    later[-1, :, :, 6:] += 5  # The final unused values are not carried out either.
    assert torch.equal(before, current_log_probs(policy, Path(later, .3), steps))
    later[1, 0, 1, 7] += 1  # While denoising they lead to the joints, so there they count.
    assert not torch.equal(before[:, 0], current_log_probs(policy, Path(later, .3), steps)[:, 0])


def test_log_probability_is_the_gaussian_one():
    sample, mean = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    expected = torch.distributions.Normal(mean, .4).log_prob(sample)
    assert torch.allclose(executed_log_prob(sample, mean, .4, torch.tensor([3, 1]), False), torch.stack([expected[0].sum(), expected[1, :1].sum()]))
    assert torch.allclose(executed_log_prob(sample, mean, .4, torch.tensor([3, 1]), True), torch.stack([expected[0, :, :6].sum(), expected[1, :1, :6].sum()]))


def test_clipping_stops_the_pull_only_in_the_rewarded_direction():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.5, 1.5, .5, .5])).requires_grad_()
    losses, _ = clipped_losses(new, old, torch.tensor([1., -1., 1., -1.]), .2)
    losses.sum().backward()
    assert new.grad[0] == 0 and new.grad[3] == 0 and new.grad[1] != 0 and new.grad[2] != 0


def test_the_gradient_matches_a_problem_with_a_known_answer():
    """With a velocity linear in the latent the action is Gaussian, so the chance of success has a formula."""
    count, scale, wanted, rows = 5, .5, .35, 400_000
    slope, steps = .4, torch.full((rows,), 2)
    push = torch.tensor(.3, dtype=torch.float64, requires_grad=True)

    def velocity(latent, _):
        return slope * latent + push.to(latent.dtype)

    # Success: the first joint of step 1 ends above ``wanted``. Its mean and variance follow the denoising steps.
    mean, variance = torch.zeros((), dtype=torch.float64), torch.ones((), dtype=torch.float64)
    for i in range(count):
        time, size = 1 - i / count, 1 / count
        keep = 1 - size * (slope + scale ** 2 / 2 * (1 + (1 - time) * slope))
        mean = keep * mean - size * push * (1 + scale ** 2 / 2 * (1 - time))
        variance = keep ** 2 * variance + scale ** 2 * time * size
    chance = .5 * torch.erfc((wanted - mean) / torch.sqrt(2 * variance))
    truth, = torch.autograd.grad(chance, push)

    torch.manual_seed(1)
    latents = [torch.randn(rows, 4, 8)]
    for i in range(count):
        time, size = 1 - i / count, 1 / count
        v = velocity(latents[-1], None).detach()
        latents.append(latents[-1] - size * (v + scale ** 2 / 2 * (latents[-1] + (1 - time) * v)) + scale * math.sqrt(time * size) * torch.randn(rows, 4, 8))
    path = Path(torch.stack(latents), scale)
    success = (path.latents[-1][:, 1, 0] > wanted).float()
    assert float(success.mean()) == pytest.approx(float(chance), abs=.004)

    def estimate(counted):
        push.grad = None
        old = current_log_probs(velocity, path, counted)
        policy_backward(velocity, path, counted, old, success - success.mean(), .2, 1 / rows)
        return -float(push.grad)

    print('gradient', estimate(steps), 'known answer', float(truth))
    assert estimate(steps) == pytest.approx(float(truth), rel=.15)


class Attempt:
    def __init__(self, policy, seeds, noise=.3):
        paths = [sample_path(policy, (4, 8), 4, noise, [seed], 'cpu').latents[:, 0] for seed in seeds]
        self.success = bool(paths[-1][-1][1, 0] > .5)
        self.decisions = [dict(sample=None, latents=latents, rows=2) for latents in paths]


def learner(policy, rate=3e-3, **options):
    pull = torch.nn.Parameter(torch.zeros(1))  # Stands for weights only the SFT batch reaches.
    return Learner([*policy.parameters(), pull], lambda samples: policy, lambda: (pull - 1).square().sum(), rate, **options), pull


def test_the_learner_improves_success_with_the_sft_pull_beside_it():
    policy = Follower(3)
    learn, pull = learner(policy, rate=5e-3, batch=32, most_change=5.)

    def rate():
        return float((sample_path(policy, (4, 8), 4, .3, range(10 ** 6, 10 ** 6 + 512), 'cpu').latents[-1][:, 1, 0] > .5).float().mean())

    first, seed = rate(), 0
    for _ in range(40):
        groups = [[Attempt(policy, [seed + g * 8 + e]) for e in range(8)] for g in range(16)]
        seed += 128
        report = learn.update(groups, .3)
        assert report['applied'] and report['mixed'] > 8
    assert rate() > first + .1 and float(pull) > .05 and learn.sft_weight is not None and learn.undone == 0


def test_a_step_that_changes_too_much_is_taken_back_completely():
    policy = Follower(3)
    learn, _ = learner(policy, rate=1., most_change=.5)
    groups = [[Attempt(policy, [g * 8 + e, 1000 + g * 8 + e]) for e in range(8)] for g in range(4)]
    before = [parameter.detach().clone() for parameter in learn.parameters]
    report = learn.update(groups, .3)
    assert report['undone'] and report['restored'] and not report['applied'] and report['change_mean'] > .5 and report['ratio_outside_clip'] > 0
    assert all(torch.equal(a, b) for a, b in zip(before, learn.parameters)) and not learn.optimizer.state_dict()['state']
    assert learn.optimizer.param_groups[0]['lr'] == .5


def test_rates_are_compared_from_the_same_weights_and_a_step_too_large_is_tried_again_smaller():
    def fresh(**options):
        torch.manual_seed(0)
        policy = Follower(3)
        return policy, learner(policy, **options)[0], [[Attempt(policy, [g * 8 + e, 1000 + g * 8 + e]) for e in range(8)] for g in range(4)]

    policy, learn, groups = fresh(rate=9., rates=(1., .001, .01), tries=4)
    report = learn.update(groups, .3)
    sizes = {row['learning_rate']: row['change_mean'] for row in report['rates']}
    chosen = max(rate for rate, size in sizes.items() if size <= .25)
    assert report['applied'] and report['learning_rate'] == chosen and not learn.rates and sizes[1.] > .5
    # What was only tried leaves no trace: the step is the one that rate alone would have made.
    _, alone, same = fresh(rate=chosen)
    assert alone.update(same, .3)['change_mean'] == pytest.approx(report['change_mean'], rel=1e-4)
    assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(learn.parameters, alone.parameters))
    # Halved until it fits, with the same gradient, and the smaller rate stays.
    _, learn, groups = fresh(rate=1., tries=12)
    report = learn.update(groups, .3)
    assert report['applied'] and len(report['tried']) > 1 and report['change_mean'] <= .5
    assert learn.optimizer.param_groups[0]['lr'] == report['learning_rate'] == .5 ** (len(report['tried']) - 1)
    _, alone, same = fresh(rate=report['learning_rate'])
    alone.update(same, .3)
    assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(learn.parameters, alone.parameters))


def test_an_update_that_runs_out_of_memory_is_made_again_from_the_same_state():
    def fresh():
        torch.manual_seed(0)
        policy = Follower(3)
        learn, _ = learner(policy, rate=.01, most_decisions=1)
        learn.waits = (0, 0)
        return learn, [[Attempt(policy, [g * 8 + e, 1000 + g * 8 + e]) for e in range(8)] for g in range(4)]

    calm, groups = fresh()
    wanted = calm.update(groups, .3)
    for place in ('sft', 'step_and_replay', 'replay'):
        learn, groups = fresh()
        failed, step = [], learn.optimizer.step

        def phase(name):
            if name == place and not failed:
                failed.append(name)
                raise RuntimeError('MPS backend out of memory')

        def after_the_step():
            step()
            if place == 'replay' and not failed:
                failed.append(place)
                raise RuntimeError('Insufficient Memory')

        learn.phase, learn.optimizer.step = phase, after_the_step
        report = learn.update(groups, .3)
        assert failed and report['memory_errors'] == 1 and report['applied'] and report['decisions'] == wanted['decisions']
        assert all(torch.equal(a, b) for a, b in zip(learn.parameters, calm.parameters)) and learn.sizes == calm.sizes
    learn, groups = fresh()
    learn.phase = lambda name: (_ for _ in ()).throw(RuntimeError('shapes do not fit'))
    with pytest.raises(RuntimeError, match='shapes'):
        learn.update(groups, .3)


def test_filling_up_the_last_batch_changes_nothing():
    reports, weights = [], []
    for batch in (24, 32, 48):  # 32 decisions: filled up by 16, by none, and again by 16.
        torch.manual_seed(0)
        policy = Follower(3)
        learn, _ = learner(policy, rate=.01, batch=batch)
        reports.append(learn.update([[Attempt(policy, [g * 8 + e, 1000 + g * 8 + e]) for e in range(8)] for g in range(2)], .3))
        weights.append(torch.cat([parameter.detach().flatten() for parameter in learn.parameters]))
    assert reports[0]['decisions'] == 32 and reports[0]['applied']
    for report, weight in zip(reports[1:], weights[1:]):
        assert torch.allclose(weight, weights[0], atol=1e-6) and report['change_mean'] == pytest.approx(reports[0]['change_mean'], rel=1e-3)


def test_a_few_decisions_stand_for_all_on_average():
    learn, _ = learner(Follower(3), rate=.01, most_decisions=3, seed=1)

    class Long:
        decisions = list(range(10))

    drawn = [learn._decisions(Long, 2.) for _ in range(4000)]
    assert all(len({row for row, _ in some}) == 3 for some in drawn)
    totals = np.array([sum(row * value for row, value in some) for some in drawn])
    assert abs(totals.mean() - 2 * sum(range(10))) < 2
    Long.decisions = [1, 2]
    assert learn._decisions(Long, 2.) == [(1, 2.), (2, 2.)]


def test_a_restored_learner_takes_the_same_next_step():
    def one(learn, policy, first):
        learn.update([[Attempt(policy, [first + g * 8 + e, first + 1000 + g * 8 + e]) for e in range(8)] for g in range(4)], .3)

    torch.manual_seed(0)
    policy = Follower(3)
    learn, pull = learner(policy, rate=.01)
    one(learn, policy, 0)
    copied = copy.deepcopy((policy.state_dict(), pull.detach(), learn.state()))
    again = Follower(3)
    other, other_pull = learner(again, rate=.5)
    again.load_state_dict(copied[0])
    with torch.no_grad():
        other_pull.copy_(copied[1])
    other.restore(copied[2])
    one(learn, policy, 5000)
    one(other, again, 5000)
    assert all(torch.equal(a, b) for a, b in zip(learn.parameters, other.parameters))
    assert learn.sizes == other.sizes and learn.sft_step()['applied']


def test_time_wasted_counts_only_beyond_the_recording_and_only_in_groups_that_always_succeed():
    values, ratios = length_advantages([[5., 6., 8., 20.], [3., 4., 5., 5.], None], [5., 5., 5.], .5)
    assert values[0] == pytest.approx(.5 * (.45 - np.array([0, .2, .6, 1.]))) and values[0].sum() == pytest.approx(0)
    assert values[1] is None and values[2] is None and ratios[1] == pytest.approx([.6, .8, 1., 1.])


def timed(policy, successes, seed=0):
    """Groups with these outcomes; the durations grow with the episode's number."""
    groups = []
    for g, group in enumerate(successes):
        groups.append([Attempt(policy, [seed + 100 * g + e, seed + 1000 + 100 * g + e]) for e in range(len(group))])
        for e, (attempt, success) in enumerate(zip(groups[-1], group)):
            attempt.success, attempt.outcome = success, {'error': 'lost'} if success is None else dict(episode_s=5. + e)
    return groups


def test_time_wasted_is_added_to_a_gradient_of_the_mixed_groups_that_stays_the_same_to_the_bit():
    good, bad, mixed, error = [True] * 8, [False] * 8, [True, False] * 4, [True] * 7 + [None]

    def run(successes, weight, sft_weight=None):
        torch.manual_seed(0)
        policy, seen = Follower(3), []
        learn, _ = learner(policy, rate=1e-3, batch=5, most_decisions=1, most_change=5., length_weight=weight)
        learn.sft_weight, inner = sft_weight, learn._gradient

        def watched(rows, *rest):
            found = inner(rows, *rest)
            seen.append(([value for _, value in rows], [None if p.grad is None else p.grad.clone() for p in learn.parameters], found))
            return found

        learn._gradient = watched
        return learn.update(timed(policy, successes), .3, [6.] * len(successes)), seen, [p.detach().clone() for p in learn.parameters]

    same = lambda a, b: all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a, b, strict=True))
    plain, (alone,), before = run([mixed, good, bad, mixed, error], 0.)
    report, (first, second), after = run([mixed, good, bad, mixed, error], .5)
    assert first[0] == alone[0] and same(first[1], alone[1]) and first[2][0] == alone[2][0] and all(torch.equal(a, b) for a, b in zip(first[2][1], alone[2][1], strict=True))
    for key in ('groups', 'mixed', 'decisions', 'policy_norm', 'policy_loss', 'sft_norm'):
        assert report[key] == plain[key], key
    assert not same(after, before) and 'length_norm' not in plain
    assert report['length_groups'] == report['all_success'] == 1 and report['length_decisions'] == 8 and report['length_time_ratio'] == pytest.approx(8.5 / 6)
    assert report['length_share'] == pytest.approx(report['length_norm'] / report['policy_norm']) and report['length_norm'] > 0
    # Its part of the whole gradient, recomputed from the two gradients and the SFT one, which here reaches one weight alone.
    dot = lambda a, b: sum(float((x * y).sum()) for x, y in zip(a, b, strict=True) if x is not None and y is not None)
    sft = (report['sft_norm'] * report['sft_weight']) ** 2
    whole = dot(first[1], first[1]) + 2 * dot(first[1], second[1]) + dot(second[1], second[1]) + sft
    assert report['length_of_total'] == pytest.approx((dot(first[1], second[1]) + dot(second[1], second[1])) / whole, rel=1e-4)
    assert report['gradient_norm'] == pytest.approx(math.sqrt(whole), rel=1e-4)
    # Nobody slower than the recording: exactly the step without the option.
    fast = [[True] * 2, mixed]
    assert same(run(fast, .5)[2], run(fast, 0.)[2]) and run(fast, .5)[0]['length_groups'] == run(fast, .5)[0]['length_of_total'] == 0
    # Without any mixed group the wasted time alone teaches; without the option nothing does.
    only, parts, _ = run([good, bad], .5, sft_weight=1e-9)
    assert only['length_of_total'] == pytest.approx(1)
    assert only['applied'] and only['mixed'] == 0 and len(parts) == 1 and only['length_share'] is None and run([good, bad], 0., sft_weight=1.)[0]['why']


def test_less_time_is_wasted_after_an_update():
    """The gradient's direction: what the fast episodes did becomes more likely, what the slow ones did less."""
    policy = Follower(3)
    learn, _ = learner(policy, rate=1e-3, length_weight=.5, most_change=5.)
    learn.sft_weight = 0.
    groups = timed(policy, [[True] * 8] * 4)
    chance = lambda which: sum(float(current_log_probs(policy, Path(row['latents'][:, None], .3), torch.tensor([2])).sum()) for group in groups for e in which for row in group[e].decisions)
    before = chance((0, 1)), chance((6, 7))
    assert learn.update(groups, .3, [6.] * 4)['applied']
    assert chance((0, 1)) - before[0] > 0 > chance((6, 7)) - before[1]


def test_without_a_mixed_group_nothing_changes():
    policy = Follower(3)
    learn, _ = learner(policy)
    group = [Attempt(policy, [seed]) for seed in range(8)]
    for attempt in group:
        attempt.success = False
    before = [parameter.detach().clone() for parameter in learn.parameters]
    assert learn.update([group], .3)['why'] and all(torch.equal(a, b) for a, b in zip(before, learn.parameters))


def test_an_update_makes_success_more_likely():
    policy = Follower(3)
    adam = torch.optim.Adam(policy.parameters(), 3e-3)

    def rate(seed):
        path = sample_path(policy, (4, 8), 4, .3, range(seed, seed + 512), 'cpu')
        return path, path.latents[-1][:, 1, 0] > .5

    first = float(rate(10 ** 6)[1].float().mean())
    for update in range(60):
        path, good = rate(update * 512)
        value = torch.tensor(np.concatenate(advantages(good.reshape(64, 8).tolist())[0]), dtype=torch.float32)
        steps = torch.full((512,), 2)
        old = current_log_probs(policy, path, steps)
        adam.zero_grad()
        policy_backward(policy, path, steps, old, value, .2, 1 / 512)
        adam.step()
    assert float(rate(10 ** 6)[1].float().mean()) > first + .15
    assert all(math.isfinite(float(row.sum())) for row in log_probs(policy, path, steps))
