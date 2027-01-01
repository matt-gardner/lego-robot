"""facts_score.py FACTS.jsonl : which plain geometry of a hand tells whether it holds. AUC within each piece, so that easy pieces do not count as good hands."""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from so101 import arm_planner as planner
from so101.play.piles import Piles
sys.path.insert(0, '/tmp/audit/gg/experiments/planner_takeover')
from hemmed_in import firmness


def normals(cloud, tree, rows):
    """The surface's direction at some of the cloud's points, from their neighbours; and how flat it is there."""
    found = []
    for near in tree.query_ball_point(cloud[rows], .0025):
        part = cloud[near] - cloud[near].mean(0)
        size, axes = np.linalg.eigh(part.T @ part)
        found.append(np.r_[axes[:, 0], size[0] / max(size[1], 1e-15)])
    return np.array(found).reshape(-1, 4)


def features(cloud, tree, site, turn):
    local = (cloud - site) @ turn
    pads = (np.abs(local[:, 1]) < planner.FINGER_HALF_WIDTH) & (local[:, 2] > -planner.PAD_BELOW) & (local[:, 2] < planner.PAD_ABOVE)
    inside = np.flatnonzero(pads)
    centre = (cloud.min(0) + cloud.max(0)) / 2
    row = dict(points=len(inside), far=-float(np.linalg.norm(cloud.mean(0) - site)), lean=float(turn[2, 2]), firm=firmness(cloud, (0, site, turn)), middle=-abs(float(((cloud.min(0) + cloud.max(0)) / 2 - site) @ turn[:, 1])))
    if len(inside) < 3:
        return row | dict(square=0., both=0., width=-.05, deep=0., wide=0., high=0., level=-1.)
    x = local[inside, 0]
    low, high = x.min(), x.max()
    ends = [inside[x < low + .0015], inside[x > high - .0015]]
    facing = [float(np.abs(normals(cloud, tree, end[:: max(1, len(end) // 12)])[:, :3] @ turn[:, 0]).mean()) for end in ends]
    return row | dict(square=min(facing), both=sum(facing) / 2, width=-float(high - low), deep=float(np.ptp(local[inside, 2])), wide=float(np.ptp(local[inside, 1])),
                      high=-float(local[inside, 2].max()), level=-float(abs(turn[2, 0])))


if __name__ == '__main__':
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    rows = [json.loads(line) for line in open(sys.argv[1])]; groups, scenes = collections.defaultdict(list), {}
    for row in rows:
        if row['pile'] not in scenes:
            r = piles.record(row['pile']); scenes[row['pile']] = planner.Scene([r['raw'][p] for p in r['parts']], np.array(r['poses']), [])
        cloud = scenes[row['pile']].clouds[row['target']]
        groups[row['pile'], row['target']].append((features(cloud, cKDTree(cloud), np.array(row['site'][:3]), planner.rotation(row['site'][3:])), row['good'], row))
    print('hands', len(rows), 'hold', sum(r['good'] for r in rows), 'pieces', len(groups), 'pieces with a holding hand', sum(any(g for _, g, _ in some) for some in groups.values()))
    for name in next(iter(groups.values()))[0][0]:
        wins = pairs = 0
        for some in groups.values():
            good, bad = [f[name] for f, g, _ in some if g], [f[name] for f, g, _ in some if not g]
            wins += sum((a > b) + .5 * (a == b) for a in good for b in bad); pairs += len(good) * len(bad)
        print(f'{name:8} {wins / pairs if pairs else float("nan"):.2f} of {pairs} pairs')
    for key, some in groups.items():
        print(*key, 'hold', sum(g for _, g, _ in some), 'of', len(some), [round(row['moved'] * 1e3) for _, g, row in some if g])
