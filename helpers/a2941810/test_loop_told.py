"""told() of loop_play.py on some rows, in a scratch copy of the recordings folder; no GPU, no server, nothing of the loop is touched."""
import json
import os
from pathlib import Path
import shutil
import sys

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main():
    from loop_play import told
    from so101.trajectory_data import load_trajectory
    P, S = Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(os.environ['LEGO_PLANNER']) / 'loop/test-told'
    real, scratch = P / 'rl-starts-1/data', S / 'data'
    shutil.rmtree(S, ignore_errors=True)
    (scratch / 'trajectories').mkdir(parents=True)
    for name in ('piles', 'robot', 'catalog', '.rust-pile-flat-index.json'):
        (scratch / name).symlink_to((real / name).resolve())
    try:
        for row in [r for r in json.loads((P / 'loop-4/STARTS.json').read_text()) if r['command'] in ('place', 'grasp', 'push')][:6]:
            shutil.copytree((real / 'trajectories' / row['trajectory']).resolve(), scratch / 'trajectories' / row['trajectory'])
            same = told(row, scratch, S)
            t = load_trajectory(scratch / 'trajectories' / row['trajectory'])
            other = dict(row, command='place', target=(t.command['target_index'] + 1) % len(t.parts), goal=[.21, -.05])
            new = told(other, scratch, S)
            u = load_trajectory(scratch / 'trajectories' / new['trajectory'])
            u.validate()
            print(row['command'], 'as recorded: unchanged', same is row, '| anew:', u.command, u.doc['sft_exclusion'], 'relative link', os.readlink(scratch / 'trajectories' / new['trajectory']), 'same motion', u.doc['motion_sha256'] == t.doc['motion_sha256'], 'again the same', told(other, scratch, S)['trajectory'] == new['trajectory'])
    finally:
        shutil.rmtree(S)


if __name__ == '__main__':
    main()
