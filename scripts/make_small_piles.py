"""Make piles like the published ones, check them, and stage them outside the dataset.

usage: make_small_piles.py build DATA RUN --kind scatter|heap|crowd|'large crowd' --seeds 100000:100010 [--workers 1]
       make_small_piles.py stage DATA STAGED RUN... [--first 5001]
       make_small_piles.py publish DATA STAGED

``build`` drops and settles one pile per seed and applies the published piles' checks: the generator's own, no hard
motion, no ejected part, and 30 s at rest, both continued and rebuilt from the saved poses. ``stage`` copies accepted
piles to STAGED/pile_NNNN with names no published or staged pile has, refusing a start that already exists. ``publish``
adds the staged piles to DATA/piles and never changes one that is there. Hold validation piles out before publishing.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from so101.pile_catalog import digest

HERE = Path(__file__).parent
LIST = 'catalog/pile-eligible/list-v26-studrole-r2.json'
KINDS = {  # Pieces and where they drop, as in the published piles of that size.
    'scatter': ['--min-parts', '15', '--max-parts', '40', '--region-m', '0.30', '--spawn-annulus', '-0.22', '0', '0.155', '0.275', '0.38'],
    'heap': ['--min-parts', '40', '--max-parts', '69', '--region-m', '0.04'],
    # A settled pile is set up anew at most 4 times: of ten large ones 4 stayed after 2 or 3 times and only 2 more in up to 12.
    'crowd': ['--min-parts', '40', '--max-parts', '79', '--region-m', '0.04', '--resettle', '4'],
    'large crowd': ['--min-parts', '80', '--max-parts', '130', '--region-m', '0.04', '--resettle', '4'],
}
MOST = 130  # Pieces.
DEEPEST_MM = .25  # Parts pressed further into each other than in any published crowded pile are left out.
AT_REST = dict(LEGOPHYS_PROFILE='exact', POST_ACCEPT_SECONDS='30', POST_ACCEPT_PATH_MM='0.5', POST_ACCEPT_ROT_RAD='0.05',
               POST_ACCEPT_REJECT_MM='1.0', POST_ACCEPT_FLAG_MM='0.1', POST_ACCEPT_COLD='1')


def start_of(doc):
    """Hash of what a pile is at its start: pieces, their catalog versions and their rest poses."""
    pieces = [[row['part_id'], row['manifest_sha256'], pose] for row, pose in zip(doc['plan'], doc['final_poses_xyzwxyz'], strict=True)]
    return digest(json.dumps(pieces, separators=(',', ':')).encode())


def build(data, run, kind, seeds, workers):
    environment = os.environ | dict(LEGO_PILE_CATALOG_STORE=str(data / 'catalog/rust-pile-catalogs'))
    script = lambda name, *args, **settings: subprocess.run([sys.executable, HERE / name, *map(str, args)], env=environment | settings, check=True)
    if run.exists():
        raise SystemExit(f'{run} exists')
    script('run_piles_parallel.py', '--python', sys.executable, '--workers', workers, '--seeds', seeds, '--output', run, '--',
           '--record-generation', '--scene-rule', 'v13-rim', '--eligible', data / LIST, '--engine-override', '--settle-s', 20, *KINDS[kind],
           '--status', f'{kind} pile by make_small_piles.py; list-v26-studrole-r2; scene v13-rim', LEGOPHYS_PROFILE='exact', LEGOPHYS_GEN_SETTLE_SWITCH='1')
    script('apply_hard_motion_gate.py', run)
    script('ejection_gate.py', run)
    script('post_accept_gate.py', run, **AT_REST, POST_ACCEPT_WORKERS=str(workers))


def stage(data, staged, runs, first=1):
    """Copy accepted piles under new names, numbered from ``first`` on. Returns ``{name: (source, pieces)}``."""
    staged.mkdir(parents=True, exist_ok=True)
    folders = [folder for root in (data / 'piles', staged) for folder in root.glob('pile_*')]
    starts, sources = {}, set()
    for folder in folders:
        starts[start_of(json.loads((folder / 'pile.json').read_text()))] = folder.name
        if folder.parent == staged:
            sources.add(json.loads((folder / 'source.json').read_text())['source'])
    number = max([first - 1, *(int(folder.name.split('_')[1]) for folder in folders)])
    added = {}
    for run in runs:
        for row in json.loads((run / 'accepted.json').read_text())['accepted']:
            source = run / row['pile']
            if str(source) in sources:
                continue
            body = (source / 'pile.json').read_bytes()
            doc = json.loads(body)
            if not doc['passed'] or len(doc['plan']) > MOST:
                raise SystemExit(f'{source} was accepted but failed a check or has more than {MOST} pieces')
            if twin := starts.get(start_of(doc)):
                print(f'{source} starts exactly like {twin}; left out')
                continue
            if doc['deepest_overlap_mm'] > DEEPEST_MM:
                print(f"{source} has parts {doc['deepest_overlap_mm']:.2f} mm inside each other; left out")
                continue
            number += 1
            name = f'pile_{number:04d}'
            partial = staged / f'.{name}'
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir()
            (partial / 'pile.json').write_bytes(body)
            (partial / 'source.json').write_text(json.dumps(dict(source=str(source), pile_sha256=digest(body), use='training only')))
            partial.rename(staged / name)
            starts[start_of(doc)] = name
            added[name] = str(source), len(doc['plan'])
    return added


def publish(data, staged):
    """Add staged piles that DATA/piles lacks, each complete or not at all. Returns their names; changes nothing there."""
    added = []
    for source in sorted(staged.glob('pile_*')):
        target, body = data / 'piles' / source.name, (source / 'pile.json').read_bytes()
        if digest(body) != json.loads((source / 'source.json').read_text())['pile_sha256']:
            raise SystemExit(f'{source} changed after it was staged')
        if target.exists():
            if (target / 'pile.json').read_bytes() != body:
                raise SystemExit(f'{target} is another pile')
            continue
        partial = target.with_name(f'.{source.name}')
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(source, partial)
        if digest((partial / 'pile.json').read_bytes()) != digest(body):
            raise SystemExit(f'{partial} was not copied whole')
        partial.rename(target)
        added.append(source.name)
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest='action', required=True)
    making = actions.add_parser('build')
    making.add_argument('data', type=Path)
    making.add_argument('run', type=Path)
    making.add_argument('--kind', choices=KINDS, required=True)
    making.add_argument('--seeds', required=True, help='first:end; the published piles used seeds below 100000')
    making.add_argument('--workers', type=int, default=1)
    staging = actions.add_parser('stage')
    staging.add_argument('data', type=Path)
    staging.add_argument('staged', type=Path)
    staging.add_argument('runs', type=Path, nargs='+')
    staging.add_argument('--first', type=int, default=1, help='smallest number a new pile may get')
    publishing = actions.add_parser('publish')
    publishing.add_argument('data', type=Path)
    publishing.add_argument('staged', type=Path)
    args = parser.parse_args()
    if args.action == 'build':
        build(args.data.resolve(), args.run.resolve(), args.kind, args.seeds, args.workers)
    elif args.action == 'publish':
        print('published', *publish(args.data, args.staged))
    else:
        for name, (source, pieces) in stage(args.data, args.staged, [run.resolve() for run in args.runs], args.first).items():
            print(name, pieces, 'pieces from', source)


if __name__ == '__main__':
    main()
