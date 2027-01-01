"""The table that a trainer needs for a set, built by the trainer's own function, pile by pile in several processes. usage: table_set.py DEST [PROCESSES] [--compare]     DEST is a name below data/corrections"""
import copy
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [os.environ['CHECKOUTS'] + '/lego-robot-turned/src']
from so101.control_model.view_rows import VERSION, _build, view_table
from so101.sft_view import SftView, current

C, say = Path(os.environ['LEGO_ROOT']) / 'data/corrections', lambda *a: print(time.strftime('%T'), *a, flush=True)
numbers = [int(a) for a in sys.argv[2:] if a.isdigit()]
VIEW = SftView(C / sys.argv[1] / 'sft/revisions' / current(C / sys.argv[1] / 'sft'))


def piece(piles):
    """The table of some piles; recordings are only ever compared within one pile."""
    view = copy.copy(VIEW)
    view._open = type(VIEW._open)()
    segments = {key: spec for key, spec in VIEW.report['segments'].items() if key.split('/')[0] in piles}
    view.report = dict(VIEW.report, segments=segments, train_segments=list(segments))
    return _build(view)


if __name__ == '__main__':
    path = VIEW.root.parents[1] / 'indexes' / f'{VIEW.revision}-v{VERSION}.json'
    assert not VIEW.report['validation_segments'] and not VIEW.report['prefix_audit']
    sizes = {}
    for key in VIEW.report['segments']:
        sizes[key.split('/')[0]] = sizes.get(key.split('/')[0], 0) + 1
    order = sorted(sizes, key=sizes.get, reverse=True)  # Many small jobs, the largest piles first.
    jobs = [set(order[i::200]) for i in range(200)]
    segments, joined = {}, {}
    with multiprocessing.get_context('fork').Pool(numbers[0] if numbers else 6) as pool:
        for i, part in enumerate(pool.imap_unordered(piece, [job for job in jobs if job])):
            segments.update(part['segments'])
            joined.update({tuple(row[:2]): row[2:] for row in part['joined']})
    say(len(segments), 'segments,', len(joined), 'joined')
    table = dict(version=VERSION, revision=VIEW.revision, segments={key: segments[key] for key in VIEW.report['segments']}, joined=[[*a, *b] for a, b in joined.items()])
    if '--compare' in sys.argv:
        there = json.loads(path.read_text())
        mine = json.loads(json.dumps(table))
        say('same as the whole build: segments', there['segments'] == mine['segments'], '| joined', sorted(map(str, there['joined'])) == sorted(map(str, mine['joined'])), len(there['joined']))
        raise SystemExit
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix('.tmp')
    part.write_text(json.dumps(table))
    part.replace(path)
    view_table(VIEW)
    say('written', path.stat().st_size // 10 ** 6, 'MB')
