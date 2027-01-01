"""Add newer sets to a set that is checked already, in minutes: the base's entries are taken over as they were checked, only the new sets are checked anew.

usage: extend_set.py DEST BASE NEW-SET... [--drop FILE]     DEST and BASE are names below data/corrections, sets are paths below the planner's folder; FILE lists trajectories to leave out of the base"""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src', os.environ['CODES'] + '/code-closing/scripts']
from combine_corrections import choose
from so101.corrections import beginning, open_main, publish_corrections
from so101.trajectory_data import load_trajectory
from so101.sft_view import KIND, SCHEMA, SftView, current, upcoming_piles

parser = argparse.ArgumentParser()
parser.add_argument('dest'), parser.add_argument('base'), parser.add_argument('sets', nargs='*'), parser.add_argument('--drop', type=Path, nargs='*', default=[])
parser.add_argument('--older', nargs='*', default=[], help='sets that are added, but not as newest ones'), parser.add_argument('--replaces', nargs='*', default=[], help='sets whose entries leave the base first')
parser.add_argument('--names', nargs='*', default=['corrections/grasp-turned-piece-20261226', 'corrections/grasp-turned-hand-20261226', 'other-commands/round-3-addition-D'], help='sets whose entries the base only calls newest')
parser.add_argument('--weights', nargs='*', default=[], metavar='SET=WEIGHT', help='how much a newest set counts in the draws, by the name it has at the end; 1 for the others')
parser.add_argument('--kinds', type=Path, help='{recording id: kind}: the new recordings it names become newest sets of their own, SET-KIND, so that each kind has a weight')
parser.add_argument('--only', type=Path, nargs='*', help='lists with one pile/trajectory per line: of the new sets only these are taken'), parser.add_argument('--name', help='one name for all new sets together, as a round of attempts')
args = parser.parse_args()
DATA, P, W = Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER']), Path(__file__).parent
dest, base, say = DATA / 'corrections' / args.dest, DATA / 'corrections' / args.base, lambda *a: print(time.strftime('%T'), *a, flush=True)
assert not dest.exists(), 'choose a new name'
main = open_main(DATA)
report = json.loads((base / 'sft/revisions' / current(base / 'sft') / 'collection.json').read_text())
assert report['made_for'] == main.revision and report['normalization'] == main.report['normalization'], 'the base was made for another view'
def listed(path):
    """Trajectories to leave out: one per line, or {"leave_out": {set: [id or {"id"}]}}. What another set of the list keeps under the same name stays."""
    if path.suffix != '.json':
        return {line.split('/')[-1].strip() for line in path.read_text().splitlines() if line.strip()}
    data = json.loads(path.read_text())
    lists = {Path(name).name: {(entry['id'] if isinstance(entry, dict) else entry).split('/')[-1] for entry in data['leave_out'].get(name, ())} for name in {*data['leave_out'], *data.get('order', ())}}  # A set without entries keeps all of its own.
    kept = {folder.name for name, own in lists.items() for folder in (P / 'corrections' / name / 'trajectories').glob('pile_*/traj_*') if folder.name not in own}
    found = set().union(*lists.values())
    say(path.name, len(found), 'names listed,', len(found & kept), 'of them stay in another set of the list')
    return found - kept


drop = set().union(*map(listed, args.drop))
replaced = {folder.name for name in args.replaces for folder in (P / name / 'trajectories').glob('pile_*/traj_*')}
gone = {rid for rid, row in report['recordings'].items() if row['trajectory'].split('/')[1] in drop | replaced}
groups_of = lambda: Counter(entry['same_state'] for entry in report['corrections'].values() if entry.get('same_state'))
before = groups_of()
for part in ('recordings', 'corrections', 'jumping_windows'):
    report[part] = {rid: value for rid, value in report[part].items() if rid not in gone}
report['segments'] = {key: spec for key, spec in report['segments'].items() if spec['trajectory'].split('/')[1] not in drop | replaced}
after = groups_of()
say('base', len(report['recordings']), 'after leaving out', len(gone), f'({len(drop)} listed, {len(replaced)} replaced) | states with several targets', sum(n > 1 for n in before.values()), '->', sum(n > 1 for n in after.values()), '| torn to a single answer', sum(n > 1 and after.get(state) == 1 for state, n in before.items()))
for rid, entry in report['corrections'].items():
    if entry.get('newest') is True:  # Built before the sets had names.
        entry['newest'], = [Path(name).name for name in args.names if (P / name / 'trajectories' / report['recordings'][rid]['trajectory']).exists()]
full = lambda folder: (lambda d: (d['pile_sha256'], d['correction']['decision_tick'], d['motion_sha256'], json.dumps(d['command'], sort_keys=True)))(json.loads((folder / 'trajectory.json').read_text()))
near, taken = defaultdict(list), {row['trajectory'] for row in report['recordings'].values()}
for rid, row in report['recordings'].items():
    near[row['pile_sha256'], report['corrections'][rid]['decision_tick']].append(row['trajectory'])
where, fresh, seen, doubles = {}, {}, set(), Counter()
only = None if args.only is None else {'/'.join(line.strip().split('/')[-2:]) for path in args.only for line in path.read_text().splitlines() if line.strip()}  # pile/trajectory, or a recording's id
by_id = only is not None and any('/' not in line for line in only)
offered = set()
for root in (P / name for name in [*args.sets, *args.older]):
    found, again = choose([root])
    doubles[root.name] += again
    if by_id:
        for name, folder in found.items():
            rid = json.loads((folder / 'trajectory.json').read_text())['recording_id']
            if rid in only:
                only = only - {rid} | {name}
        if again:  # An accepted one may be the same motion from the same state as the one that was kept: that one stands for both.
            kept = {full(folder): name for name, folder in found.items()}
            for path in (root / 'trajectories').glob('pile_*/traj_*/trajectory.json'):
                rid = json.loads(path.read_text())['recording_id']
                if rid in only and full(path.parent) in kept:
                    only = only - {rid} | {kept[full(path.parent)]}
    offered |= found.keys()
    for name, folder in found.items():
        if only is not None and name not in only:
            doubles[f'{root.name}, not accepted'] += 1
            continue
        if name.split('/')[1] in drop:
            doubles[f'{root.name}, listed'] += 1
            continue
        key = full(folder)
        if name in taken or name in fresh or key in seen or any(full(base / 'trajectories' / other) == key for other in near.get(key[:2], ())):
            doubles[root.name] += 1
            continue
        seen.add(key)
        fresh[name], where[name] = folder, args.name or root.name
assert only is None or only <= offered, f'accepted but not there: {sorted(only - offered)[:3]}'
say('new', len(fresh), dict(Counter(where.values())), '| repeated, left out', dict(doubles))
scratch = DATA / 'corrections' / f'{args.dest}-new-part'
assert not scratch.exists(), 'choose a new name'
for name, folder in fresh.items():
    link = scratch / 'trajectories' / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(folder.resolve())
if fresh:
    view, skipped = publish_corrections(scratch, main, newest={name: group for name, group in where.items() if group not in {Path(other).name for other in args.older}})  # The whole check, for the new ones.
    added = view.report
else:  # Only left out: everything that stays was checked with the base.
    skipped, added = {}, dict(recordings={}, corrections={}, segments={}, jumping_windows={})
say('checked: used', len(added['recordings']), '| refused', dict(Counter(skipped.values())))
for part in ('recordings', 'corrections', 'segments'):
    assert not report[part].keys() & added[part].keys(), f'{part} of both have the same name'
identity = lambda r: {row['recording_sha256'] for row in r['recordings'].values()}
assert not identity(report) & identity(added), 'the same recording twice'
for field in ('same_state', 'turned'):
    both = {e.get(field) for e in report['corrections'].values()} & {e.get(field) for e in added['corrections'].values()} - {None}
    if field == 'same_state' and both:  # New answers to a known state: they must begin exactly like one of the known ones, as the whole check asks.
        known = {}
        for rid, entry in report['corrections'].items():
            if entry.get(field) in both:
                known.setdefault(entry[field], base / 'trajectories' / report['recordings'][rid]['trajectory'])
        begins = {state: beginning(load_trajectory(folder)) for state, folder in known.items()}
        wrong = [rid for rid, entry in added['corrections'].items() if entry.get(field) in both and beginning(load_trajectory(scratch / 'trajectories' / added['recordings'][rid]['trajectory'])) != begins[entry[field]]]
        assert not wrong, f'these begin otherwise than the others of their state: {wrong[:3]}'
        say(len(both), 'known states got new answers, all with the same beginning')
        continue
    assert not both, f'{field} of both have the same name, which needs the whole check: {sorted(both)[:3]}'
for part in ('recordings', 'corrections', 'segments', 'jumping_windows'):
    report[part].update(added[part])
report['train_segments'] = sorted(report['segments'])
# Names decide the shares, as each counts the same. The new attempts share one, the wrongly turned hands have two, so that they keep the share they had without the attempts.
for rid, entry in report['corrections'].items():
    if entry.get('newest'):
        entry['set'] = where.get(report['recordings'][rid]['trajectory']) or entry.get('set') or entry['newest']  # Where it really came from; only for the record.
    if str(entry.get('newest', '')).startswith('grasp-attempts-'):
        entry['newest'] = 'grasp-attempts-tonight'
    elif entry.get('newest') == 'grasp-turned-hand-20261226':
        entry['newest'] += f"-{int(report['recordings'][rid]['recording_sha256'][:8], 16) % 2 + 1}"
if args.kinds:
    kinds = json.loads(args.kinds.read_text())
    assert not [rid for rid in added['corrections'] if rid not in kinds], 'new recordings without a kind'
    for rid in added['corrections']:
        report['corrections'][rid]['newest'] += f'-{kinds[rid]}'
report['set_weights'] = {**(report.get('set_weights') or {}), **{name: float(value) for name, value in (part.split('=') for part in args.weights)}}  # The base's stay as they are.
assert report['set_weights'].keys() <= {entry.get('newest') for entry in report['corrections'].values()}, 'weights of unknown sets'
report['summary'] = dict(train_segments=len(report['train_segments']), validation_segments=0, recordings=len(report['recordings']), excluded=dict(Counter(report['summary']['excluded']) + Counter(skipped.values())))
# The leak check, over everything that will be drawn from.
held = {main.report['segments'][k]['trajectory'] for k in main.report['validation_segments']}
upcoming = upcoming_piles(DATA / 'sft')
names = {n.split('/')[0] for n in held} | set(main.report['validation_piles']) | set(upcoming)
shas = {r['pile_sha256'] for r in main.report['reserved_entries']} | {r['pile_sha256'] for r in main.report['recordings'].values() if r['trajectory'] in held} | set(main.report['validation_piles'].values()) | set(upcoming.values())
judged = {json.loads(line)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for line in open(f)} | {f.name for g in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*', 'corrections/*/*EVALUATION-ONLY*', 'other-commands/*/*EVALUATION-ONLY*') for f in P.glob(f'{g}/trajectories/pile_*')} | {f.name for g in ('other-commands/*EVALUATION-ONLY*',) for f in P.glob(f'{g}/data/trajectories/pile_*')} | {row['trajectory'].split('/')[0] for f in P.glob('other-commands/*EVALUATION-ONLY*/TEST.json') for row in json.loads(f.read_text())}
leak = [row['trajectory'] for row in report['recordings'].values() if row['trajectory'].split('/')[0] in names | judged or row['pile_sha256'] in shas]
say('LEAK CHECK against', len(names), 'held, validation and upcoming piles,', len(main.report['reserved_entries']), 'reserved entries,', len(judged), 'piles that judged weights:', 'OK, none' if not leak else f'PROBLEM {len(leak)} {leak[:5]}')
if leak:
    raise SystemExit(1)
for name in sorted(row['trajectory'] for row in report['recordings'].values()):
    link = dest / 'trajectories' / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to((scratch if name in where else base).joinpath('trajectories', name).resolve(strict=True))
body = (json.dumps(dict(report, schema=SCHEMA, kind=KIND), indent=1, sort_keys=True, allow_nan=False) + '\n').encode()
revision = hashlib.sha256(body).hexdigest()
folder = dest / 'sft/revisions' / revision
folder.mkdir(parents=True)
(folder / 'collection.json').write_bytes(body)
final = SftView(folder)
for key in [*added['segments'], *sorted(set(report['segments']) - set(added['segments']))[::200]]:
    final.segment(key)  # Opens the recording through the new links and compares the rows' digest.
(dest / 'sft/CURRENT.json').write_text(json.dumps(dict(revision=revision)))
kept = {row['trajectory']: rid for rid, row in final.report['recordings'].items()}
groups = defaultdict(list)
for name, rid in kept.items():
    groups[final.report['corrections'][rid].get('newest', 'older')].append(name)
say('used', len(kept), '| newest', sum(len(v) for k, v in groups.items() if k != 'older'))
for group, own in groups.items():
    print(f'  {str(group):36} {len(own):6} on {len({n.split("/")[0] for n in own}):4} piles', dict(Counter(final.report['recordings'][kept[n]]['command'] for n in own)))
say('view', dest / 'sft', revision[:12], '| turned scenes', len({e['turned'] for e in final.report['corrections'].values() if e.get('turned')}))
