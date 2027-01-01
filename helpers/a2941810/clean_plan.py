"""From link-map.json, the keep list and the sizes: what is needed directly, what is needed because something kept links to it, and what nothing needs. Read-only. usage: clean_plan.py [OUT.tsv]"""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

from link_map import ROOT, unit

W = Path(__file__).parent
KEEP = {  # Pattern of a unit: why.
    r'data/data/(piles|robot|engine|trajectories|catalog|sft-audited-20261226)$': 'base: piles, robot, engine, the ordinary recordings the draw reads',
    r'data/data/corrections/(round-rl52|turns-live-3|held-sets-[12]|learn-taught-1|guard.*|loop-live-.*)$': 'read by the draw or the learning check; the loop opens every loop-live set again at a restart (fresh.json, names)',
    r'data/outputs/(loop-1|loop-1-live|loop-1-fork-390|grpo-1|c-1|night-[123]|scratch-a2941810|rl-test-1|rl-sft-1|rl-sft-2.*|original-entity-sft-256-k|depth-mask-image)$': 'key weights, the code in use',
    r'data/(play|status)($|/)': 'simulator and dashboard',
    r'data/data/collection-logs/episode-tests/(rl-24-rc6|loop-rc6-4)$': 'server running or needed again',
    r'planner/(data|loop.*|results.*|code.*|src.*)$': 'loop lessons, simulator recordings, reports',
    r'planner/other-commands/(rl-starts-1|standard-30|matt-.*|fresh-places-30|far-test-1|grpo-measure-.*|rl-measure-.*|practice-.*|standard-.*|far-loop.*|ways-.|rest-n3|any-n3|round-[23]-sets|early)$': 'tests, starts, fixed lists, practice (keep list)',
    r'planner/work(/|$)': "the planner helpers' own folder: theirs to name",
    r'code(/|$)': 'code'}


def main(out=None):
    pairs = json.loads((W / 'link-map.json').read_text())
    targets, sources = defaultdict(dict), defaultdict(dict)
    for p in pairs:
        targets[p['source']][p['target']] = p['links']
        sources[p['target']][p['source']] = p['links']
    size = {}
    for line in (W / 'folder-sizes-lego.txt').read_text().splitlines():
        kb, path = line.split('\t')
        size[path[len(ROOT) + 1:]] = int(kb) / 1048576
    read = {line.split('\t')[0] for line in (Path(ROOT) / 'planner/results/draw-reads-0101.tsv').read_text().splitlines()[1:]}
    units = set()
    for base in ('data', 'planner', 'code', *('data/' + x for x in ('outputs', 'data')), 'data/data/corrections', 'data/data/collection-logs', 'data/data/collection-logs/episode-tests', 'planner/other-commands', 'planner/corrections'):
        folder = Path(ROOT) / base
        units |= {unit(str(p)) for p in folder.iterdir() if p.is_dir() and not p.is_symlink()}
    units |= {p['source'] for p in pairs} | {p['target'] for p in pairs if not p['target'].startswith('outside')}  # Also what is itself a link (data/data/catalog), or lies deeper than the units above.
    why = {u: next((w for pattern, w in KEEP.items() if re.match(pattern, u)), None) for u in units}
    for u in units & read:
        why[u] = why[u] or 'read now: results/draw-reads-0101.tsv'
    def covers(u):
        """The unit itself, those above it and those below it: a link to a part needs the whole, a link to the whole all its parts."""
        return [v for v in why if v == u or u.startswith(v + '/') or v.startswith(u + '/')]
    todo, done = [u for u in units if why[u]], set()
    while todo:
        u = todo.pop()
        if u in done:
            continue
        done.add(u)
        for t in targets.get(u, ()):
            for v in covers(t):
                if not why[v]:
                    why[v] = f'{targets[u][t]} links from {u}'
                    todo.append(v)
    rows = []
    for u in sorted(units):
        if any(v != u and v.startswith(u + '/') for v in units):
            continue
        rows.append((size.get(u), u, 'KEEP' if why[u] else 'FREE', why[u] or 'nothing kept links to it; links from: ' + (', '.join(sorted(sources.get(u, {}))[:3]) or 'nowhere')))
    rows.sort(key=lambda r: -(r[0] or 0))
    text = 'GB\tfolder\tverdict\twhy\n' + ''.join(f"{'?' if s is None else f'{s:.2f}'}\t{u}\t{v}\t{w}\n" for s, u, v, w in rows)
    if out:
        Path(out).write_text(text)
    for v in ('KEEP', 'FREE'):
        own = [r for r in rows if r[2] == v]
        print(v, len(own), 'folders', round(sum(r[0] or 0 for r in own), 1), 'GB known;', sum(r[0] is None for r in own), 'without a size')
    return rows, why, sources, targets


if __name__ == '__main__':
    main(*sys.argv[1:])
