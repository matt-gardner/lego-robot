"""Several steps on the same tries, held by the probabilities they were drawn with."""
import copy
import sys

sys.path[:0] = ['tests']
import numpy as np
import pytest
import torch

from test_rl_update import Follower, learner
from so101.control_model.rl_update import sample_path


class Try:
    """As the run keeps them: with the probability of every action step as it was drawn. Success: the first joint ends high in its last decision."""

    def __init__(self, policy, seeds, noise=.3):
        paths = [sample_path(policy, (4, 8), 4, noise, [seed], 'cpu') for seed in seeds]
        self.name = f'try-{seeds[0]}'
        self.success = bool(paths[-1].latents[-1][0, 1, 0] > .5)
        self.decisions = [dict(sample=None, latents=path.latents[:, 0], probs=path.probs[:, 0], rows=2) for path in paths]


def tries(policy, groups=4, long=lambda g, e: 2, seed=0):
    return [[Try(policy, [seed + 1000 * g + 10 * e + k for k in range(long(g, e))]) for e in range(8)] for g in range(groups)]


def numbers(policy):
    return [p.detach().clone() for p in policy.parameters()]


def test_one_pass_in_one_part_is_the_step_of_before():
    one, two = Follower(3), Follower(3)
    groups = tries(one)
    first, _ = learner(one, rate=1e-3, batch=16)
    second, _ = learner(two, rate=1e-3, batch=16)
    a, b = first.update(groups, .3), second.several(groups, .3, passes=1, parts=1)
    assert a['applied'] and b['applied'] and b['stored_apart_mean'] < 1e-5
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(one.parameters(), two.parameters(), strict=True))
    assert a['change_mean'] == pytest.approx(b['change_mean'], rel=1e-3) and a['ratio_outside_clip'] == pytest.approx(b['ratio_outside_clip'], abs=1e-6)


def test_a_first_pass_that_goes_too_far_is_taken_back_to_the_bit_and_repeated_at_half_the_rate():
    policy = Follower(3)
    learn, pull = learner(policy, rate=50., batch=16)
    groups, before = tries(policy), numbers(policy)
    report = learn.several(groups, .3, passes=3, parts=2)
    assert [p['taken_back'] for p in report['passes']] == [True] * 4 and not report['applied'] and report['learning_rate'] == 50 / 8
    assert all(torch.equal(p, q) for p, q in zip(policy.parameters(), before, strict=True)) and float(pull.detach()) == 0
    assert learn.optimizer.state_dict()['state'] == {}
    learn, _ = learner(policy, rate=5e-3, batch=16)
    report = learn.several(groups, .3, passes=3, parts=2)
    first = [p['taken_back'] for p in report['passes']]
    assert first[0] and not all(first) and report['applied'] and report['learning_rate'] < 5e-3 and report['ratio_outside_clip'] <= .2


def test_it_ends_once_enough_lies_outside_and_keeps_the_pass_before_a_bad_one():
    policy = Follower(3)
    learn, _ = learner(policy, rate=2e-4, batch=16)
    report = learn.several(tries(policy), .3, passes=60, parts=2, enough=.15, too_far=.2)
    outside = [p['ratio_outside_clip'] for p in report['passes']]
    print([round(x, 3) for x in outside])
    assert report['applied'] and 1 < len(outside) < 60 and all(x < .15 for x in outside[:-1]) and outside[-1] >= .15
    kept = [p for p in report['passes'] if not p['taken_back']]
    assert report['ratio_outside_clip'] == kept[-1]['ratio_outside_clip'] <= .2 and report['steps'] == 2 * len(kept)
    again = learn._apart_from_stored([(d, 0.) for g in tries(Follower(3)) for e in g for d in e.decisions], .3)
    assert again[1] == pytest.approx(report['ratio_outside_clip'], abs=.06)  # The weights left are those of the last kept pass (all decisions, also of groups without a value).


def test_a_later_pass_that_goes_too_far_leaves_the_one_before():
    policy = Follower(3)
    learn, _ = learner(policy, rate=2e-4, batch=16)
    groups, states = tries(policy), []
    measure = learn._apart_from_stored

    def watched(*args):
        states.append(numbers(policy))
        found = measure(*args)
        return (found[0], .5) if len(states) == 4 else (found[0], 0.)  # Before, pass 1, pass 2, then the third too far.
    learn._apart_from_stored = watched
    report = learn.several(groups, .3, passes=9, parts=2)
    assert [p['taken_back'] for p in report['passes']] == [False, False, True] and report['steps'] == 4 and report['learning_rate'] == 2e-4
    assert all(torch.equal(p, q) for p, q in zip(policy.parameters(), states[2], strict=True))


def test_a_long_try_has_no_more_weight_than_a_short_one():
    policy = Follower(3)
    learn, _ = learner(policy, batch=16)
    groups, seen = tries(policy, long=lambda g, e: 2 + 5 * (e % 2)), []
    batches = learn._batches

    def watched(rows, *rest, **more):
        if not torch.is_grad_enabled():
            return batches(rows, *rest, **more)
        seen.extend(rows)
        return batches(rows, *rest, **more)
    learn._batches = watched
    learn.several(groups, .3, passes=1, parts=1)
    of = {id(d): e for g in groups for e in g for d in e.decisions}
    whole = {}
    for row, value in seen:
        whole[id(of[id(row)])] = whole.get(id(of[id(row)]), 0.) + value
    for g in groups:
        won = [abs(whole[id(e)]) for e in g if e.success and id(e) in whole]
        assert not won or max(won) == pytest.approx(min(won))


def test_tries_drawn_by_other_weights_are_refused():
    policy = Follower(3)
    groups = tries(Follower(4))
    learn, _ = learner(policy, batch=16)
    before = numbers(policy)
    report = learn.several(groups, .3)
    assert not report['applied'] and 'not applied' in report['why'] and all(torch.equal(p, q) for p, q in zip(policy.parameters(), before, strict=True))


def test_it_raises_success_faster_than_one_step():
    def rate(policy):
        return float((sample_path(policy, (4, 8), 4, .3, range(10 ** 6, 10 ** 6 + 512), 'cpu').latents[-1][:, 1, 0] > .5).float().mean())

    found = {}
    for name in ('one', 'several'):
        policy = Follower(3)
        learn, _ = learner(policy, rate=2e-3, batch=32, most_change=5.)
        first = rate(policy)
        for cycle in range(12):
            groups = tries(policy, 16, lambda g, e: 1, 10 ** 5 * (cycle + 1))
            learn.several(groups, .3) if name == 'several' else learn.update(groups, .3)
        found[name] = rate(policy) - first
    print(found)
    assert found['several'] > found['one'] > 0


def test_what_the_lessons_move_is_measured_on_the_same_decisions():
    policy = Follower(3)
    learn, _ = learner(policy, rate=2e-4, batch=16)
    learn.several(tries(policy, 3), .3, passes=1)
    before = learn.now_probs(.3)
    assert learn.moved_since(before, .3) == dict(change_mean=0., ratio_outside_clip=0.)
    with torch.no_grad():
        policy.own.weight.add_(.05)
    found = learn.moved_since(before, .3)
    assert found['change_mean'] > .01 and found['ratio_outside_clip'] > 0


def test_all_decisions_of_a_try_and_the_mean_of_many_draws_go_the_same_way():
    """``most_decisions`` None: every decision once. A few by lot are right only on average; each try counts the same either way."""
    policy = Follower(3)
    groups = tries(policy, long=lambda g, e: 3 + 2 * (e % 3))
    taught = [e for group in groups if 0 < sum(e.success for e in group) < 8 for e in group]

    def gradient(most, seed=0):
        learn, _ = learner(policy, rate=1e-3, batch=16)
        learn.most_decisions, learn.rng, learn.gradient_clip, found = most, np.random.default_rng(seed), 1e9, {}
        before = numbers(policy)
        learn.optimizer.step = lambda: found.update(g=torch.cat([p.grad.flatten().clone() for p in learn.parameters if p.grad is not None]))
        report = learn.several(groups, .3, passes=1, parts=1)
        assert all(torch.equal(p, q) for p, q in zip(policy.parameters(), before, strict=True))
        return found['g'], report['decisions']
    whole, count = gradient(None)
    assert count == sum(len(e.decisions) for e in taught)
    few = [gradient(2, seed) for seed in range(60)]
    assert all(n == 2 * len(taught) for _, n in few)
    alike = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    assert alike(sum(g for g, _ in few), whole) > .97 and alike(few[0][0], whole) < alike(sum(g for g, _ in few), whole)


def test_reading_off_the_halves_changes_nothing_that_is_learned():
    one, two = Follower(3), Follower(3)
    groups, halves = tries(one, groups=8), [0, 1, 1, 0, 1, 0, 0, 1]
    (first, _), (second, _) = learner(one, rate=1e-3, batch=16), learner(two, rate=1e-3, batch=16)
    a, b = first.several(groups, .3, passes=2, parts=4), second.several(groups, .3, passes=2, parts=4, halves=halves)
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(one.parameters(), two.parameters(), strict=True))
    assert first.rng.random() == second.rng.random() and 'halves_alike' not in a and a['change_mean'] == pytest.approx(b['change_mean'], rel=1e-3)
    assert set(b['halves_alike']) == {'gradient', 'step'} and all(-1 <= v <= 1 for v in b['halves_alike'].values())


def test_the_halves_are_those_of_the_groups(monkeypatch):
    """Against each half learned from alone: one step, every number looked at."""
    monkeypatch.setattr('so101.control_model.rl_update.SOME', 1)
    policy = Follower(3)
    groups, halves, found = tries(policy, groups=8), [0, 1, 1, 0, 1, 0, 0, 1], []
    for which in (0, 1):
        learn, _ = learner(policy, rate=1e-3, batch=16, gradient_clip=1e9)
        learn.optimizer.step = lambda: found.append(torch.cat([p.grad.flatten().clone() for p in policy.parameters()]))
        learn.several([group for group, half in zip(groups, halves) if half == which], .3, passes=1, parts=1)
    learn, _ = learner(Follower(3), rate=1e-3, batch=16)
    told = learn.several(groups, .3, passes=1, parts=1, halves=halves)['halves_alike']['gradient']
    assert told == pytest.approx(float(torch.nn.functional.cosine_similarity(*found, dim=0)), abs=2e-3)
