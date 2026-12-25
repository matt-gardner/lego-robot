"""One state, several targets: a policy that ignores the target gets 0, one that plans like the planner 1."""
import numpy as np
import pytest

from so101.same_state import compare


def world(targets=3, states=20):
    rng = np.random.default_rng(0)
    names = [f's{i}' for i in range(states) for _ in range(targets)]
    ends = rng.normal(size=(len(names), 3)) * .1
    return names, np.stack([ends * .3, ends], 1), rng


def test_a_plan_that_follows_the_target_and_one_that_does_not():
    names, wanted, rng = world()
    same = compare(names, wanted, wanted)
    assert same['separation'] == [1., 1.] and same['own_target_nearest'] == 1 and same['error_mm'] == [0, 0]
    first = {name: i for i, name in reversed(list(enumerate(names)))}
    blind = compare(names, wanted[[first[name] for name in names]], wanted)  # The same plan whatever the target.
    assert blind['separation'] == [0., 0.] and abs(blind['own_target_nearest'] - 1 / 3) < 1e-9 and abs(blind['chance'] - 1 / 3) < 1e-9
    middle = np.stack([wanted[[i for i, n in enumerate(names) if n == name]].mean(0) for name in names])
    half = compare(names, .5 * wanted + .5 * middle, wanted)
    np.testing.assert_allclose(half['separation'], [.5, .5], atol=1e-6)


def test_a_constant_mistake_is_an_error_but_not_a_lack_of_separation():
    names, wanted, _ = world()
    found = compare(names, wanted + [.02, 0, 0], wanted)
    assert found['separation'] == [1., 1.] and found['error_mm'] == [20, 20]


def test_targets_the_planner_treats_alike_say_nothing():
    names, wanted, rng = world(states=2)
    wanted[:3] = wanted[0]
    found = compare(names, rng.normal(size=wanted.shape), wanted)
    assert found['states_compared'] == [1, 1] and found['states'] == 2


def test_a_pile_with_many_states_counts_once():
    names, wanted, _ = world(states=6)
    plans = wanted.copy()
    plans[:12] = 0  # The four states of one pile are ignored, one state each of two others is followed.
    piles = ['a'] * 12 + ['b'] * 3 + ['c'] * 3
    assert compare(names, plans, wanted)['separation'] == [0, 0]
    found = compare(names, plans, wanted, piles=piles)
    assert found['separation'] == [1, 1] and found['piles'] == 3 and found['by_pile'] == dict(a=0, b=1, c=1)


def test_training_and_evaluation_sets_are_never_exchanged(lego_data):
    pytest.importorskip('torch')
    from so101.corrections import CorrectionBatches, publish_corrections
    from test_corrections import correct, main_view

    main = main_view(lego_data, held=['kept'])
    marked = dict(entry=dict(use='evaluation only', same_state=dict(id='s')), state='s')
    correct(lego_data, 'kept-one', pile='pile_0009', **marked)
    correct(lego_data, 'wrong-pile', **marked)
    correct(lego_data, 'unmarked', pile='pile_0009')
    kept = next(row for row in main.report['recordings'].values() if row['trajectory'].endswith('kept'))
    main.report['reserved_entries'].append(dict(pile_sha256=kept['pile_sha256']))  # As the live view keeps its validation piles.
    view, skipped = publish_corrections(lego_data.root / 'corrections/first', main, evaluation=True)
    assert list(view.report['recordings']) == ['kept-one'] and skipped == {'wrong-pile': 'its pile is not in the validation set', 'unmarked': 'not marked for evaluation'}
    with pytest.raises(ValueError, match='evaluation only'):
        CorrectionBatches(lego_data.root / 'corrections/first/sft', None)
    from so101.train_entity_sim import train
    with pytest.raises(ValueError, match='evaluation only'):
        train(lego_data.root / 'corrections/first/sft', None, 'x', 1, 32, 4, 'blind', 'cpu', 1e-4, 0, False, None, None, 1., 0., 1., .1, False, 1., 1., 1, 0., None, 1, 'all')
    with pytest.raises(ValueError, match='no usable'):
        publish_corrections(lego_data.root / 'corrections/first', main)


from lego_data_fixture import lego_data  # noqa: E402,F401
