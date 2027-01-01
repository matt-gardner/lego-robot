"""weigh.py FACTS.jsonl : what room round a grip may weigh in the order: AUC within each piece for holding, for leaving others alone, and for both at once."""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from so101 import all_grasps, any_grasps, arm_planner as planner
from so101.play.piles import Piles


def main():
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    rows, scenes, groups = [json.loads(l) for l in open(sys.argv[1])], {}, collections.defaultdict(list)
    for row in rows:
        if row['pile'] not in scenes:
            r = piles.record(row['pile']); s = planner.Scene([r['raw'][p] for p in r['parts']], np.array(r['poses']), []); scenes[row['pile']] = s, all_grasps.Pile(s)
        scene, pile = scenes[row['pile']]; site, turn, cloud = np.array(row['site'][:3]), planner.rotation(row['site'][3:]), scene.clouds[row['target']]
        tree = cKDTree(cloud); hold = any_grasps.hold(cloud, any_grasps.surface(cloud, tree), tree.query_ball_point(site, .04), site, turn)
        near = np.linalg.norm(pile.points[pile.owner != row['target']] - site, axis=1).min()
        groups[row['pile'], row['target']].append((hold, near, row['good'], row['moved'] <= .01))
    def auc(score, label):
        wins = pairs = 0
        for some in groups.values():
            a, b = [score(h, n) for h, n, *l in some if label(*l)], [score(h, n) for h, n, *l in some if not label(*l)]
            wins += sum((x > y) + .5 * (x == y) for x in a for y in b); pairs += len(a) * len(b)
        return f'{wins / max(pairs, 1):.2f} ({pairs})'
    for reach in (.01, .02):
        for weight in (0., .2, .4, .8):
            score = lambda h, n: h + weight * min(n, reach) / reach
            print(f'within {reach * 1e3:.0f} mm, weight {weight}: holds', auc(score, lambda g, c: g), '| calm', auc(score, lambda g, c: c), '| holds and calm', auc(score, lambda g, c: g and c))


if __name__ == '__main__':
    main()
