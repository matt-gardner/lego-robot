"""Adds the second part to the review page and copies its videos. Can be run again."""
import json
from pathlib import Path
import shutil

R = Path('/mnt/data/lego-planner-takeover/review')
F = 'same-state-20261225'
HEAD = 'New training data: same moment, different task'
O = Path('/mnt/data/lego-planner-takeover/other-commands/videos/final')
S = Path('/tmp/planner/same')
videos = [
    (S / 'grasp-at-rest-p074a-0.mp4', 'Grasp, arm at rest: two pieces', 'The camera sees no piece from here. The model is told by numbers in which direction its piece lies. Pile 1565.'),
    (S / 'grasp-approach-p079a-0.mp4', 'Grasp, on the way down: three pieces', 'The first two pieces are in the wrist camera\'s picture at the start, the third is not. Pile 1663.'),
    (S / 'grasp-hovering-p002a-7.mp4', 'Grasp, hovering: three pieces', 'The model had stopped 34 mm beside its piece and 11 mm above the height for grasping it. Pile 1496.'),
    (S / 'grasp-close-beside-p058a-7.mp4', 'Grasp, close beside the piece: three pieces', 'The hand stands 23 mm beside the piece and 13 mm above the height for grasping it. Pile 1619.'),
    (O / 'view-2-p153a-11.mp4', 'View: two pieces', 'The hand moves until the piece asked for is in the middle of its camera picture, and stays there.'),
    (O / 'place-2-p074a-50.mp4', 'Place: another piece, another goal', 'The red ring is the goal. Left the original task, in the middle another piece, right the same piece to another goal.'),
    (O / 'push-2-p091a-32.mp4', 'Push: another piece, another goal', 'The red ring is the goal. On the right the piece shoves a long white beam along on its way. Our check allows that.'),
]
text = ('This is new training data, not the model\'s behaviour: everything blue is our planner. In each video all pictures start from exactly the same moment, with the same arm position and '
        'speed and the same pieces. Only the task differs, so the model can only get them all right if it uses the task. Green is the piece asked for; the small picture is the wrist camera\'s view, '
        'drawn plainly. The greyed second at the start is what happened before the planner took over. Real speed. Only cases where the planner succeeded are kept as training data, so you see no failures here. '
        'The moments come from the model\'s own attempts. Grasp: for each of the four situations, all suitable moments sorted by pile number, and the middle one taken. '
        'View, place and push: one moment each, drawn at random from failed attempts where the planner solved the original task and at least two others (for view, one other).')
page = json.loads((R / 'index.json').read_text())
(R / F).mkdir(exist_ok=True)
entries = []
for source, title, words in videos:
    stage = R / F / f'.{source.name}.new'
    shutil.copyfile(source, stage)
    stage.rename(R / F / source.name)
    entries.append(dict(path=f'{F}/{source.name}', title=title, text=words))
page['sections'] = [section for section in page['sections'] if section['heading'] != HEAD] + [dict(heading=HEAD, text=text, videos=entries)]
stage = R / '.index.json.new'
stage.write_text(json.dumps(page, indent=1, ensure_ascii=False) + '\n')
stage.rename(R / 'index.json')
missing = [video['path'] for section in page['sections'] for video in section['videos'] if not (R / video['path']).is_file()]
print(len(page['sections']), 'sections', sum(len(s['videos']) for s in page['sections']), 'videos; missing:', missing)
