"""Makes planner-proven starts of another folder known to the practice server, which reads only rl-starts-1/data: relative links, one a recording, nothing copied. usage: link_starts.py FOLDER-BELOW-OTHER-COMMANDS"""
import json
import os
from pathlib import Path
import sys

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
name = sys.argv[1]
made = 0
for row in json.loads((P / name / 'STARTS.json').read_text()):
    source, link = P / name / 'data/trajectories' / row['trajectory'], P / 'rl-starts-1/data/trajectories' / row['trajectory']
    assert (source / 'trajectory.json').exists(), source
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        link.symlink_to(Path('../../../..') / name / 'data/trajectories' / row['trajectory'])
        made += 1
    assert (link / 'trajectory.json').read_bytes() == (source / 'trajectory.json').read_bytes()
print(name, 'links made', made)
