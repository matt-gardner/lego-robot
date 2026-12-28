"""Joins scenes lists of r4_scenes.py into one and says what kind each scene is. usage: join_scenes.py OUT.json KIND=LIST.json [KIND=LIST.json ...] [--along ALONG.json] [--stay]

KIND: ``turned`` (one answer stays, one turns 15 degrees or more) or ``small`` (a standing hand that is nearly right). Each scene gets ``kind``; publish_scenes.py makes one set of it.
--along    answers of lifted_along.py's file that bring up another piece are left out, and the scene with them if no stay and turn are left
--stay     scenes without an answer that stays are left out (alone they teach to turn always)
Stops when a recording comes twice, or a pile is held, reserved, of a test or of the guard.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

from guard import guard_piles

DATA = Path('/mnt/data/lego-planner-takeover/data')


def barred(data):
    """Held piles, the guard's, and those of all sets for evaluation only."""
    names = guard_piles(data) | set(re.findall(r'pile_\d+', (data / 'sft/held_piles.json').read_text()))
    for root in [*(data.parent / 'corrections').glob('EVALUATION-ONLY*'), *(data.parent / 'other-commands').glob('EVALUATION-ONLY*/data')]:
        names |= {path.name for path in (root / 'trajectories').glob('pile_*')}
    return names


def main():
    words, along = sys.argv[1:], set()
    if '--along' in words:
        at = words.index('--along')
        along = {row['id'] for rows in json.loads(Path(words[at + 1]).read_text()).values() for row in rows if row['along']}
        del words[at:at + 2]
    stay = '--stay' in words
    scenes, rules, out = [], {}, Counter()
    for item in [word for word in words[1:] if word != '--stay']:
        kind, _, path = item.partition('=')
        report = json.loads(Path(path).read_text())
        rules[kind] = report['rules']
        for scene in report['scenes']:
            left = [entry for entry in scene['recordings'] if entry['id'] not in along]
            if len(left) < len(scene['recordings']):
                if not any(entry['stay'] for entry in left) or all(entry['stay'] for entry in left):
                    out[kind, 'lifts another piece along'] += 1
                    continue
                out[kind, 'an answer less, which lifts another piece along'] += 1
            if stay and not any(entry['stay'] for entry in left):
                out[kind, 'no answer that stays'] += 1
                continue
            scenes.append(dict(scene, recordings=left, kind=kind, made_in=scene['set']))
    twice = [name for name, count in Counter(entry['id'] for scene in scenes for entry in scene['recordings']).items() if count > 1]
    assert not twice, twice
    wrong = {scene['pile'] for scene in scenes} & barred(DATA)
    assert not wrong, wrong
    Path(words[0]).write_text(json.dumps(dict(rules=rules, scenes=scenes, left_out={f'{kind}: {why}': count for (kind, why), count in out.items()}), indent=0))
    print(len(scenes), 'scenes,', sum(len(scene['recordings']) for scene in scenes), 'recordings,', len({scene['pile'] for scene in scenes}), 'piles,', len({(scene['pile'], scene['target']) for scene in scenes}), 'pieces;', dict(Counter((scene['kind'], scene['recordings'][0]['turned']) for scene in scenes)))
    print('left out:', dict(out))
    print('small, answers a scene:', dict(Counter(len(scene['recordings']) for scene in scenes if scene['kind'] == 'small')))


if __name__ == '__main__':
    main()
