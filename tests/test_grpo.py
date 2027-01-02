"""The RL trainer's parts that need no model: the starting point, what a try is worth, the settings, and what is kept of the tries."""
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from so101.grpo import Settings, read_settings, unusual, worth
from so101.grpo_starts import StartRule, Starts
from so101.grpo_tries import for_the_planner

LEVELS = StartRule().levels


class Recording(dict):
    """Rest until .5 s, the grip ``reach`` seconds later; a camera frame every 1/30 s."""
    def __init__(self, reach=4.5):
        n = int((.5 + reach + 3) / .002)
        phase = np.array(['approach'] * n, dtype='<U10')
        phase[:250], phase[250 + int(reach / .002):] = 'settle', 'close'
        super().__init__(tick_phase=phase)
        self.observation_ticks = np.round(np.arange(0, n * .002, 1 / 30) / .002).astype(int)


def row(i, command='place', **more):
    return dict(name=f'r{i}', command=command, trajectory=f'pile_{i:04}/t', kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), pieces=50, before_s=4.5, **more)


def filled(count=40, state=None, ahead=20, rule=StartRule(), reach=4.5, rows=None):
    asked = []
    starts = Starts(lambda _: Recording(reach), asked.append, rule, state, ahead)
    for r in rows or [row(i) for i in range(count)]:
        starts.add(r)
    return starts, asked


def played(starts, won, kind='place ordinary', count=1, of=8):
    """``count`` starts at the kind's level with ``won`` of ``of``."""
    about = {'place goal far': dict(goal_mm=280), 'place piece far': dict(piece_mm=290), 'grasp': dict(command='grasp')}.get(kind, {})
    names = [f'p{len(starts.rows) + i}' for i in range(count)]
    for name in names:
        starts.rows[name], starts.at[name] = dict(row(0), **about, name=name, base=name), starts.now(kind)
    return starts.record(names, [(won, of)] * count)


def test_begins_as_the_rule_says():
    starts, _ = filled()
    assert [starts.words()[kind][0] for kind in ('place ordinary', 'place piece far', 'place goal far', 'grasp', 'push', 'view')] == ['rest', 'rest', 3.5, 'rest', 'rest', 'rest']


def test_moves_closer_and_back_only_after_enough_tries():
    starts, _ = filled()
    assert played(starts, 1, count=5) == {} and starts.now('place ordinary') == 3
    assert 'place ordinary' in played(starts, 1) and starts.now('place ordinary') == 2
    assert starts.tries['place ordinary'] == []  # Counted anew at the new level.
    assert played(starts, 8, count=5) == {}
    assert played(starts, 8) and starts.now('place ordinary') == 3
    assert played(starts, 8, count=8) == {} and starts.now('place ordinary') == 3  # No further than rest.


def test_the_limits_themselves_do_not_move_it():
    starts, _ = filled()
    starts.level['grasp'] = 1
    assert played(starts, 8, 'grasp', 5, of=10) == {} and starts.now('grasp') == 1
    starts.tries.clear()
    assert played(starts, 7, 'grasp', 5, of=20) == {} and starts.now('grasp') == 1


def test_kinds_do_not_touch_each_other_and_there_is_a_closest():
    starts, _ = filled()
    for _ in range(5):
        played(starts, 0, 'place goal far', 6)
    assert starts.now('place goal far') == 0 and starts.now('place ordinary') == starts.now('place piece far') == starts.now('grasp') == 3


def test_only_tries_at_the_level_count():
    starts, _ = filled()
    names = [f'x{i}' for i in range(6)]
    for name in names:
        starts.rows[name], starts.at[name] = dict(row(0), name=name, base=name), 2
    assert starts.record(names, [(0, 8)] * 6) == {} and starts.now('place ordinary') == 3


@pytest.mark.parametrize('level', range(4))
def test_half_of_every_ten_from_rest_and_most_others_at_the_level(level):
    starts, _ = filled(200, dict(level={'place ordinary': level}), ahead=200)
    starts.plan(np.random.default_rng(0))
    at = [starts.at[name] for name in starts.planned]
    assert len(at) == 200 and all(sum(a == 3 for a in at[i:i + 10]) >= 5 for i in range(0, 200, 10))
    others = [a for a in at if a != 3]
    if level < 2:
        assert np.mean([a == level for a in others]) > .6 and max(others) <= level + 1
    assert [starts.rows[name]['base'] for name in starts.planned] == [f'r{i}' for i in range(200)]  # The list's order stays.


def test_a_closer_start_lies_before_the_grip():
    starts, asked = filled(40, dict(level={'place ordinary': 1}))
    starts.plan(np.random.default_rng(1))
    late = [r for r in asked if r['kind'] == 'late']
    assert late and all(r['late']['phase'] == 'close' and r['late']['offset_s'] == -r['before_s'] < 0 for r in late)


def test_what_a_short_recording_lacks_begins_at_rest():
    starts, _ = filled(10, dict(level={'place ordinary': 2}), 10, reach=2.)
    starts.plan(np.random.default_rng(0))
    assert all(starts.at[name] == 3 for name in starts.planned)


def test_no_gap_is_jumped_and_a_refused_start_goes():
    starts, _ = filled(30)
    starts.plan(np.random.default_rng(0))
    a, b, c, d = starts.planned[:4]
    assert starts.ready({a: 'ready', b: 'asked', c: 'ready'}) == [a]
    assert starts.ready({a: 'ready', b: 'refused: no', c: 'ready', d: 'asked'}) == [a] and b not in starts.planned
    starts.plan(np.random.default_rng(1))
    new = starts.planned[1]
    assert starts.planned[:4] == [a, new, c, d] and starts.ready({a: 'ready', new: 'ready', c: 'ready', d: 'asked'}) == [a, new, c]


def test_a_start_without_an_answer_gives_way_once_the_server_is_silent(monkeypatch, capsys):
    now = [0.]
    monkeypatch.setattr('so101.grpo_starts.time.monotonic', lambda: now[0])
    starts, asked = filled(30)
    starts.plan(np.random.default_rng(0))
    names = list(starts.planned)
    said = {name: 'ready' for name in names[:12] if name != names[7]}
    assert starts.ready(said) == names[:7]
    now[0] = 170.
    assert starts.ready(said) == names[:7]
    said[names[12]] = 'ready'  # It still works, so the one that is missing may come.
    now[0] = 300.
    assert starts.ready(said) == names[:7] and starts.ready(said) == names[:7]
    now[0] = 500.
    assert starts.ready(said) == [name for name in names[:13] if name != names[7]] and names[7] in capsys.readouterr().out
    starts.plan(np.random.default_rng(1))
    assert names[7] not in starts.planned and len(starts.planned) == 20  # Another one takes its place at the end.


def test_only_refusals_are_believed_from_an_earlier_process(tmp_path, monkeypatch):
    from so101.exchange import send
    from so101.grpo import Trainer

    memory, server = tmp_path / 'memory/s', tmp_path / 's'
    memory.mkdir(parents=True)
    server.mkdir()
    (memory / 'server.json').write_text(json.dumps(dict(server=str(server), info=dict(mode='training', slots=2))))
    (memory / 'starts.json').write_text(json.dumps({'r0': 'asked', 'r1_2-5s': 'ready', 'r1': 'refused: no', 'test-9': 'ready'}))
    pile = next(f'pile_{i}' for i in range(99) if int(sha256(f'pile_{i}'.encode()).hexdigest(), 16) % 5)
    (tmp_path / 'list.json').write_text(json.dumps([dict(row(i), use='training', trajectory=f'{pile}/t') for i in range(3)]))
    (tmp_path / 'barred.json').write_text('{"barred": []}')
    send(server, 'start-r0', dict(start='r0', ready=True))  # Answered after the earlier process had ended, and forgotten by the server a moment later.
    monkeypatch.setattr(Trainer, 'settle_s', 0.)
    trainer = object.__new__(Trainer)
    trainer.s, trainer.saved_tasks, trainer.update = Settings(**dict(NEEDED, server=str(server), server_memory=str(tmp_path / 'memory'), starts_file=str(tmp_path / 'list.json'), barred_piles=str(tmp_path / 'barred.json')), start_rule=StartRule(on=False)), None, 1
    trainer._reach_the_server()
    assert trainer.asked == {'r1': 'refused: no', 'test-9': 'ready'} and len(list(server.glob('change-*'))) == 2  # A fixed test's start is not of this list and stays.
    send(server, 'start-r1_2-5s', dict(start='r1_2-5s', ready=True))  # Too late: it was dropped.
    assert trainer._ready() == [] and 'r1_2-5s' not in trainer.asked and trainer.asked['r0'] == 'asked'


def test_the_dashboard_is_told_what_is_being_played(tmp_path):
    from so101.grpo import Trainer

    starts, _ = filled(rows=[row(0), row(1, goal_mm=300)], state=dict(level={'place goal far': 1}), rule=StartRule(from_rest_of_ten=0, to_each_side=0.))
    starts.plan(np.random.default_rng(0))
    trainer = object.__new__(Trainer)
    trainer.out, trainer.update, trainer.starts = tmp_path, 7, starts
    trainer._tell_what_is_played(starts.planned, starts.rows)
    told = json.loads((tmp_path / 'now.json').read_text())
    assert told['update'] == 7 and told['starts'] == {
        '0': dict(name='r0', kind='place ordinary', command='place', pieces=50, level='rest'), '1': dict(name='r1_2-5s', kind='place goal far', command='place', pieces=50, level=2.5)}


def test_pushes_and_views_count_back_from_the_last_stroke_and_the_hold():
    class Strokes(Recording):
        def __init__(self, phases):
            phase = np.concatenate([[name] * int(seconds / .002) for name, seconds in phases])
            dict.__init__(self, tick_phase=phase)
            self.observation_ticks = np.round(np.arange(0, len(phase) * .002, 1 / 30) / .002).astype(int)
    made = dict(push=Strokes([('settle', .5), ('approach', 4.), ('push', 3.), ('retract', 1.), ('approach', 3.), ('push', 2.), ('rest', 1.)]), view=Strokes([('settle', .5), ('approach', 3.), ('view', 1.)]))
    asked = []
    starts = Starts(lambda r: made[r['command']], asked.append, StartRule(from_rest_of_ten=0, to_each_side=0.), dict(level=dict(push=1, view=2)))
    starts.add(row(0, 'push'))
    starts.add(row(1, 'view'))
    starts.plan(np.random.default_rng(0))
    assert asked[0]['late'] == dict(phase='push', offset_s=-2.5, occurrence=-1) and asked[0]['name'] == 'r0_2-5s'
    assert asked[1]['kind'] == 'whole'  # A view has no 3.5 s before its hold.
    assert [r['command'] for r in asked] == ['push', 'view'] and starts.words()['push'] == [2.5, 0, 0]


def test_a_refused_start_is_replaced_by_the_next_of_its_kind_in_its_place():
    rows = [row(i, 'push' if i % 5 == 2 else 'place') for i in range(60)]
    starts, asked = filled(rows=rows)
    starts.plan(np.random.default_rng(0))
    names, asked[:] = list(starts.planned), []
    said = {name: 'ready' for name in names} | {names[2]: 'refused: no', names[3]: 'refused: no'}
    assert starts.ready(said) == names[:2]  # Nobody moves up into a gap before it is filled.
    starts.plan(np.random.default_rng(1))
    assert [r['command'] for r in asked] == ['push', 'place'] and starts.planned[2:4] == [r['name'] for r in asked] and starts.planned[4:] == names[4:]
    assert starts.ready(said | {name: 'ready' for name in starts.planned}) == starts.planned and len(starts.planned) == 20


def test_level_and_tries_survive_a_restart():
    starts, _ = filled()
    played(starts, 1, count=6)
    played(starts, 4, count=2)
    again, _ = filled(state=json.loads(json.dumps(starts.state())))
    assert again.words()['place ordinary'] == [3.5, 8, 16]


def test_without_the_rule_every_row_begins_as_listed():
    late = dict(row(1), kind='late', late=dict(phase='close', offset_s=-2., occurrence=0), before_s=2.)
    starts, asked = filled(rule=StartRule(on=False), rows=[row(0), late])
    starts.plan(np.random.default_rng(0))
    assert [r['late'] for r in asked] == [row(0)['late'], late['late']] and starts.record(['r0'], [(0, 8)]) == {}


@pytest.mark.parametrize('wrong', [dict(begin=('rest', 'rest', 3., 'rest')), dict(levels=(2.5, 1.5, 3.5, 'rest')), dict(closer_under=.9), dict(from_rest_of_ten=11)])
def test_a_rule_that_contradicts_itself_is_refused(wrong):
    with pytest.raises(ValueError):
        StartRule(**wrong)


def tried(success, seconds=8.):
    return SimpleNamespace(success=success, outcome=dict(episode_s=seconds) if success is not None else None, decisions=[])


@pytest.fixture
def no_wobble(monkeypatch):
    monkeypatch.setattr('so101.rollout_policy.command_wobble', lambda episodes: None)


def test_success_counts_most_in_a_mixed_start(no_wobble):
    (values,), kinds = worth([[tried(True, 6.), tried(True, 10.), tried(False), tried(None)]], .5, .1)
    assert kinds == ['mixed'] and values[0] > values[1] > 0 > values[2] and values[3] == 0
    assert values[0] - values[1] < .1 < values[1] - values[2]


def test_where_all_succeed_the_shorter_one_counts_and_where_none_does_nothing(no_wobble):
    (won, lost, none), kinds = worth([[tried(True, 6.), tried(True, 10.)], [tried(False)] * 2, [tried(None)] * 2], .5, .1)
    assert kinds == ['all succeeded', 'all failed', 'error']
    assert won[0] == pytest.approx(-won[1]) and won[0] == pytest.approx(.5 * .7 * .25) and not lost.any() and not none.any()


NEEDED = dict(weights='w', server='s', server_memory='m', starts_file='f', recordings='r', robots='o', panel='p', barred_piles='b')


def write(folder, text=''):
    (folder / 'run.toml').write_text(''.join(f'{k} = "{v}"\n' for k, v in NEEDED.items()) + text)
    return folder / 'run.toml'


def test_settings_are_read_and_what_is_unusual_is_named(tmp_path):
    found = read_settings(write(tmp_path, 'noise = 0.15\ngive_way_to = "~/x"\n[start_rule]\nbegin = ["rest", "rest", "rest", "rest", "rest", "rest"]\n'))
    assert found.noise == .15 and not found.give_way_to.startswith('~') and found.tries == Settings(**NEEDED).tries
    assert unusual(found) == {'noise': [.15, .3], 'start_rule.begin': [('rest',) * 6, StartRule().begin]}
    assert unusual(Settings(**NEEDED)) == {}


@pytest.mark.parametrize('slip', ['nosie = 0.15\n', '[start_rule]\nlevel = [1.5]\n', 'tries = 1\n', 'noise = 0.0\n', 'planner_plays = "x"\n'])
def test_a_slip_in_the_settings_is_an_error(tmp_path, slip):
    with pytest.raises(ValueError):
        read_settings(write(tmp_path, slip))


def test_a_start_nobody_solved_goes_to_the_planner_once(tmp_path):
    attempts, plays, names = tmp_path / 'run/attempts', tmp_path / 'plays', ['a', 'b', 'c']
    for part in ('motion', 'decisions', 'states'):
        (attempts / part).mkdir(parents=True)
    lines = [dict(attempt=n, success=False, start='s', motion=True, outcome=dict(progress=dict(touched_target_ticks=t)), decisions=5, added_noise=.3, use='training') for n, t in zip(names, (1, 9, 4))]
    (attempts / 'attempts.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    for name in names:
        (attempts / 'motion' / f'{name}.npz').write_text(name)
        (attempts / 'decisions' / f'{name}.npz').write_text(name)
    (attempts / 'states/c.states').write_text('c')
    assert for_the_planner(attempts, names, 'engine', 7, plays) == ['c', 'b']  # The one with its states first, then the one that touched the piece longest.
    given = [json.loads(line) for line in (plays / 'attempts.jsonl').read_text().splitlines()]
    assert [line['round'] for line in given] == [-8, -8] and given[0]['states'] == 'states/c.states' and given[0]['from_rl'] == 'run'
    assert for_the_planner(attempts, names, 'engine', 9, plays) is None


def test_a_start_with_a_success_or_not_for_training_never_goes_there(tmp_path):
    attempts = tmp_path / 'attempts'
    (attempts / 'motion').mkdir(parents=True)
    (attempts / 'motion/a.npz').write_text('a')
    line = dict(attempt='a', success=False, start='s', motion=True, outcome={}, decisions=5, added_noise=.3, use='evaluation')
    (attempts / 'attempts.jsonl').write_text(json.dumps(line) + '\n' + json.dumps(dict(line, attempt='b', success=True)) + '\n')
    assert for_the_planner(attempts, ['a', 'b'], 'engine', 7, tmp_path / 'plays') is None
    with pytest.raises(ValueError):
        for_the_planner(attempts, ['a'], 'engine', 7, tmp_path / 'plays')


def test_all_decisions_of_a_try_is_a_setting_of_its_own():
    assert Settings(**NEEDED).decisions_a_try == 10 and unusual(Settings(**NEEDED, decisions_a_try=0))['decisions_a_try'] == [0, 10]
    with pytest.raises(ValueError):
        Settings(**NEEDED, decisions_a_try=-1)


@pytest.mark.parametrize('highest,outside,rate,next_rate,would', [(1e-6, .02, 1e-6, 1e-6, True), (1e-6, .05, 1e-6, 1e-6, False), (4e-6, .02, 1e-6, 2e-6, True), (1e-6, .02, 5e-7, 1e-6, True), (4e-6, .02, 4e-6, 4e-6, False)])
def test_a_lower_limit_holds_the_rate_and_the_log_says_what_the_rule_wanted(tmp_path, monkeypatch, highest, outside, rate, next_rate, would):
    import torch

    from so101.control_model import rl_update
    from so101.grpo import Trainer

    weights = torch.nn.Parameter(torch.zeros(40))
    learner = SimpleNamespace(parameters=[weights], optimizer=torch.optim.AdamW([weights], lr=rate), left_out=[], several=lambda *a, **k: dict(applied=True, ratio_outside_clip=outside, tries=1))
    trainer = object.__new__(Trainer)
    trainer.s, trainer.torch, trainer.rl_update, trainer.learner, trainer.out, trainer.update = Settings(**NEEDED, highest_rate=highest), torch, rl_update, learner, tmp_path, 1
    trainer.learns, trainer.mean, trainer._footprint, trainer._free, trainer._gpu_share = dict(w=weights), dict(w=torch.zeros(40)), lambda: None, lambda: 0., lambda *a: 0.
    monkeypatch.setattr(rl_update, 'advantages', rl_update.advantages)
    found = trainer.learn(dict(groups=[], values=[], kinds=[]))
    assert learner.optimizer.param_groups[0]['lr'] == found['next_learning_rate'] == next_rate and found['rule_would_double_the_rate'] is would


def test_a_saved_try_leaves_nothing_with_the_server(tmp_path):
    from so101.grpo_tries import SEEN, save_try

    server, folder, plan = tmp_path / 's', tmp_path / 'attempts', np.zeros((50, 6))
    for part in ('motion', 'states'):
        (server / part).mkdir(parents=True)
    (server / 'motion/u1-0-0.npz').write_bytes(b'moves')
    sample = dict({key: np.zeros(2) for key in SEEN}, roles=['target'])
    decisions = [dict(time_s=0., applied=np.zeros(6), targets=plan[:16], rows=16, seed=1, sample=sample)]
    for name in ('u1-0-0', 'u1-0-1'):  # The second has no motion.
        save_try(folder, SimpleNamespace(name=name, decisions=decisions, success=True, seed=3, outcome={}), {}, server, {}, .3)
    assert (folder / 'motion/u1-0-0.npz').read_bytes() == b'moves' and not list((server / 'motion').iterdir())
    assert [json.loads(line)['motion'] for line in (folder / 'attempts.jsonl').read_text().splitlines()] == [True, False]
