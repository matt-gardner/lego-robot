"""Puts the told distance into goal_by_heart.py and lessons.py, off unless DISTANCE=1. Run once; all or nothing for each file."""
from pathlib import Path

W = Path(__file__).parent


def change(name, changes):
    text = (W / name).read_text()
    for old, new in changes:
        assert text.count(old) == 1, (name, text.count(old), old)
        text = text.replace(old, new)
    compile(text, name, 'exec')
    (W / f'{name}.part').write_text(text)
    (W / f'{name}.part').replace(W / name)
    print('changed', name)


change('goal_by_heart.py', [
    ('''    policy.float().eval()
    policy.model.box_to_base = .78
''', '''    policy.float().eval()
    if number('DISTANCE', 0):  # Matt, Dec 30: the approximate distance piece - goal, see told_distance.py.
        from open_distance import open_distance
        config = open_distance(policy, config, norm)
        loaded = policy, config, norm
    policy.model.box_to_base = .78
'''),
    ('''    optimizer = torch.optim.AdamW([dict(params=[q for k, q in learns.items() if k not in own]), dict(params=list(own.values()))], lr=0., weight_decay=1e-10)
''', '''    new = [q for k, q in learns.items() if 'told_distance_proj' in k]
    optimizer = torch.optim.AdamW([dict(params=[q for k, q in learns.items() if k not in own and 'told_distance_proj' not in k]), dict(params=list(own.values())), *([dict(params=new)] if new else [])], lr=0., weight_decay=1e-10)
'''),
    ('''    gone = [r for r in pickle.loads(p.FILE.read_bytes()) if r['moment'] == 'gone']
''', '''    panel = pickle.loads(p.FILE.read_bytes())
    gone = [r for r in panel if r['moment'] == 'gone']
'''),
    ('''    def moved_by(rows):
''', '''    def farther():
        """How far the plan moves when the told distance alone is 10 mm more or less, on the states held back: cm nearer to the piece than with the true one."""
        from so101.control_model import told_distance
        rows, real, found = [r for i, r in enumerate(asked) if i // 2 in held], told_distance.distance, {}
        try:
            for mm in (0, 10, -10):
                told_distance.distance = lambda *a, mm=mm: (lambda far, known: ((far + mm).clamp(min=0) * known, known))(*real(*a))
                found[mm] = moved_by(rows).mean(1)
        finally:
            told_distance.distance = real
        short = np.array([r['state'] == 'short' for r in rows])
        return {'short, told 10 mm less': round(100 * float(np.median((found[0] - found[-10])[short])), 1), 'done, told 10 mm more': round(100 * float(np.median((found[0] - found[10])[~short])), 1)}

    def at_piece():
        """The hand still at the piece: leaves when done, stays when short."""
        rows = [r for r in panel if r['moment'] == 'at the piece']
        moves, short = moved_by(rows), np.array([r['state'] == 'short' for r in rows])
        leaves = {name: round(float((moves[which] > p.MOVED).mean()), 3) for name, which in (('done_leaves', ~short), ('short_leaves', short))}
        return dict(leaves, gap=round(leaves['done_leaves'] - leaves['short_leaves'], 3))

    def moved_by(rows):
'''),
    ('push_panel=back(gone), goal_turned=reacts())\n', "push_panel=back(gone), push_panel_at_piece=at_piece(), goal_turned=reacts(), **(dict(distance_moved=farther(), new_weights=round(float(new[0].detach().std()), 4)) if new else {}))\n"),
    ("        for group, own_rate in zip(optimizer.param_groups, (rate, .1 * rate)):\n", "        for group, own_rate in zip(optimizer.param_groups, (rate, .1 * rate, number('NEW_RATE', 1e-3))):\n"),
])
change('lessons.py', [
    ('''    policy.model.box_to_base = .78
''', '''    if number('DISTANCE', 0):  # Matt, Dec 30: the approximate distance piece - goal, see told_distance.py.
        from open_distance import open_distance
        config = open_distance(policy, config, normalization)
        loaded = policy, config, normalization
    assert not number('DISTANCE', 0) or config.told_distance is not None
    policy.model.box_to_base = .78
'''),
    ('''    lessons = torch.optim.AdamW([dict(params=[p for p in learns.values() if (id(p) in first) == own], lr=0.) for own in (False, True) if own is False or first], weight_decay=1e-10)
''', '''    new = {id(p) for key, p in learns.items() if 'told_distance_proj' in key}  # Starts at zero: at the usual rate it would hardly move.
    lessons = torch.optim.AdamW([dict(params=[p for p in learns.values() if (id(p) in first) == own and id(p) not in new], lr=0.) for own in (False, True) if own is False or first] + ([dict(params=[p for p in learns.values() if id(p) in new], lr=0.)] if new else []), weight_decay=1e-10)
    assert not new or first, 'the rates are given by place'
'''),
    ("            for group, own in zip(lessons.param_groups, (rate, encoder_rate)):\n", "            for group, own in zip(lessons.param_groups, (rate, encoder_rate, number('NEW_PART', 30.) * rate)):\n"),
])
