"""Writes a draft of the review page with the section "After the first training round" first. The page itself is not changed."""
import json
from pathlib import Path

R = Path('/mnt/data/lego-planner-takeover/review')
F = 'newest-weights-20261225'
HEAD = 'After the first training round'
TEXT = (
    'The model was trained for one round on corrections from our planner. It now goes to the piece it was told far more often, but it still almost never grasps it. '
    'The first two videos show old and new weights side by side, from the same start and with the same piece, on test piles that were not used for training. '
    'They show the gain on purpose, so they are not typical: we took only starts where the new weights do it and the old ones do not, sorted them by pile, and picked the middle one. '
    'In both, the arm had already set off when the model took over. '
    'Over all test starts: the hand came within 2.5 cm of the told piece at some point in 77 of 84 grasps, against 9 before. That is not success: only 1 of the 84 grasps succeeded, against 2 before. '
    'Views did improve: 47 of 79 succeeded, against 14 before. '
    'The other six videos show the new weights (orange) with our planner (blue) laid over them, as in the older sections below. They are from training piles, so they are examples and not a test. '
    'The five failures begin with the arm at rest and follow a fixed rule: 31 failed attempts sorted by how close the hand came, then taken at even steps. '
    'What to look for: the hand goes to the right piece, then hovers beside or above it instead of grasping. '
    'In these 40 attempts the planner could still grasp the piece at 1,013 of 1,030 moments.')
VIDEOS = [
    ('side-grasp-p1459-38.mp4', 'Grasp, before and after: now it goes to the piece, but does not lift it', 'Left the old weights: the hand moves away and stays about 7 cm from the piece. Right the new ones: the hand comes down to the piece, touches it and does not lift it. Both fail. Picked from the 69 starts where only the new weights came within 2.5 cm; in 1 start only the old ones did. Real speed. Pile 1459.'),
    ('side-view-p1482-295.mp4', 'View, before and after: now it succeeds', 'The task is to bring the green piece to rest near the middle of the camera picture (the box in the small picture) without touching anything. Left the old weights end with the piece at the edge, right the new ones succeed. Picked from the 38 starts where only the new weights succeeded; in 5 only the old ones did. Real speed. Pile 1482.'),
    ('5-n400a.mp4', 'Failed: touched it, did not lift it', 'This attempt came closest of the five. The piece stands among others, and from 5 of 28 moments the planner fails too (red squares). Pile 1624.'),
    ('5-n482a.mp4', 'Failed: touched it, did not lift it', 'The hand touches the piece and knocks it over. The planner turns the hand differently and still succeeds from every moment. Pile 1356.'),
    ('5-n480a.mp4', 'Failed: touched it, did not lift it', 'The hand stands around the piece for seconds without getting hold of it. The planner fails at 1 of 28 moments. Pile 1609.'),
    ('5-n432a.mp4', 'Failed: never touched it', 'The hand hovers over and beside a small piece. The planner usually has another 1 to 3 cm to go from there, and grasps it from every moment. Pile 1650.'),
    ('5-n530a.mp4', 'Failed: touched it, did not lift it', 'The hand reaches the long piece and stays there. Beside it the planner turns the hand by about 70 degrees. It fails at 1 of 32 moments, which is not among those shown. Pile 1659.'),
    ('5-n580a.mp4', 'Succeeded, started close to the piece', 'For comparison, the successful attempt of middle length out of 7. It did not begin at rest: a recording had already brought the hand close. Model and planner do nearly the same. Pile 1375.'),
]
page = json.loads((R / 'index.json').read_text())
old = [section for section in page['sections'] if section['heading'] != HEAD]
page['sections'] = [dict(heading=HEAD, text=TEXT, videos=[dict(path=f'{F}/{name}', title=title, text=text) for name, title, text in VIDEOS])] + old
stage = R / '.index-draft.json.new'
stage.write_text(json.dumps(page, indent=1, ensure_ascii=False) + '\n')
stage.rename(R / 'index-draft.json')
missing = [video['path'] for section in page['sections'] for video in section['videos'] if not (R / video['path']).is_file()]
print([(section['heading'], len(section['videos'])) for section in page['sections']], 'missing:', missing)
