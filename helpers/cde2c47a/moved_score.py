"""moved_score.py FACTS.jsonl : which plain geometry of a hand tells how far it moves other pieces. AUC within each piece, of 'moves another by more than 1 cm'; all hands, and only those that hold."""
import collections, json, sys
from pathlib import Path
import numpy as np
from so101 import all_grasps, any_grasps, arm_planner as planner
from so101.play.piles import Piles


def main():
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    rows, scenes, groups = [json.loads(l) for l in open(sys.argv[1])], {}, collections.defaultdict(list)
    for row in rows:
        if row['pile'] not in scenes:
            r = piles.record(row['pile']); s = planner.Scene([r['raw'][p] for p in r['parts']], np.array(r['poses']), []); scenes[row['pile']] = s, all_grasps.Pile(s)
        scene, pile = scenes[row['pile']]; site, turn = np.array(row['site'][:3]), planner.rotation(row['site'][3:])
        beside = pile.points[(pile.owner != row['target']) & (np.linalg.norm(pile.points - site, axis=1) < .08)]
        local = (beside - site) @ turn; x, y, z = local.T
        box = lambda w, d, h, low=-.012: -float(((np.abs(x) < w) & (np.abs(y) < d) & (z > low) & (z < h)).sum())
        groups[row['pile'], row['target']].append((dict(between=box(.012, .006, .003), round_tips=box(.03, .012, .01), round_hand=box(.045, .02, .05), above_tips=box(.03, .03, .08, .0), nearest=float(np.linalg.norm(beside - site, axis=1).min(initial=.08)),
                                                         upright=float(turn[2, 2]), opened=-row['opened'], lower=-float(site[2])), row['moved'] > .01, row['good']))
    print('hands', len(rows), 'move another over 1 cm', sum(r['moved'] > .01 for r in rows), 'of those that hold', sum(r['moved'] > .01 for r in rows if r['good']), 'of', sum(r['good'] for r in rows))
    for name in next(iter(groups.values()))[0][0]:
        told = []
        for only in (False, True):
            wins = pairs = 0
            for some in groups.values():
                calm, wild = [f[name] for f, m, g in some if not m and (g or not only)], [f[name] for f, m, g in some if m and (g or not only)]
                wins += sum((a > b) + .5 * (a == b) for a in calm for b in wild); pairs += len(calm) * len(wild)
            told.append(f'{wins / pairs if pairs else float("nan"):.2f} of {pairs}')
        print(f'{name:11}', *told, sep=' | ')


if __name__ == '__main__':
    main()
