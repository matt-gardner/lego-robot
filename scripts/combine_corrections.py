"""Make one set of corrections out of several, by links, and publish its view for training. Copies and changes nothing.

usage: combine_corrections.py DEST SET... [--data data]      DEST is data/corrections/<name>, each SET has trajectories/

The same planner motion can be in two sets, once alone and once beside other targets of its state. It is taken once, from
the group. Refusals are listed. A set that still grows is taken as it is now.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


def choose(sets):
    """``{pile/trajectory: folder}``, and how many repeated motions were left out."""
    rows = []
    for root in sets:
        for path in sorted((Path(root) / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
            doc = json.loads(path.read_text())
            entry = doc['correction']
            rows.append(((entry.get('same_state') or {}).get('id') is None, f"{doc['pile_id']}/{doc['trajectory_id']}", path.parent,
                         (doc['pile_sha256'], entry['decision_tick'], doc['motion_sha256'], json.dumps(doc['command'], sort_keys=True))))
    chosen, motions, repeated = {}, set(), 0
    for _, name, folder, motion in sorted(rows, key=lambda row: row[0]):
        if motion in motions:
            repeated += 1
            continue
        if name in chosen:
            raise ValueError(f'two different recordings are called {name}')
        motions.add(motion)
        chosen[name] = folder
    return chosen, repeated


def main():
    from so101.corrections import open_main, publish_corrections

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dest', type=Path)
    parser.add_argument('sets', type=Path, nargs='+')
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--evaluation', action='store_true', help='states on validation piles, for --same-state; never for training')
    parser.add_argument('--newest', type=Path, nargs='+', default=[], help='which of the sets are the newest; training can draw a share of its corrections from them')
    args = parser.parse_args()
    if {path.resolve() for path in args.newest} - {path.resolve() for path in args.sets}:
        raise SystemExit('--newest names a set that is not among the sets')
    if (args.dest / 'trajectories').exists():
        raise SystemExit(f'{args.dest} is there already; choose a new name')
    chosen, repeated = choose(args.sets)
    for name, folder in chosen.items():
        link = args.dest / 'trajectories' / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(folder.resolve())
    fresh = {path.resolve() / 'trajectories' for path in args.newest}
    newest = {name: folder.parent.parent.parent.name for name, folder in chosen.items() if folder.parent.parent.resolve() in fresh}
    view, skipped = publish_corrections(args.dest, open_main(args.data), evaluation=args.evaluation, newest=newest)
    print(json.dumps(dict(view=str(args.dest / 'sft'), revision=view.revision, used=len(view.report['recordings']), newest=sum(bool(entry.get('newest')) for entry in view.report['corrections'].values()), repeated_motions=repeated, refused=skipped, windows_left_out=sum(view.report['jumping_windows'].values()),
                          commands=Counter(row['command'] for row in view.report['recordings'].values())), indent=1))


if __name__ == '__main__':
    main()
