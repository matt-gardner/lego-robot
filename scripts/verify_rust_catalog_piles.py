"""Verify published Rust piles by cold-resetting the JSON and shared catalog."""
import argparse
import json
import math
from pathlib import Path

from so101.pile_state import cold_world


def verify(path):
    world = cold_world(path)
    initial = world.poses()
    world.step(1000)
    final = world.poses()
    drift = max(abs(x - y) for a, b in zip(initial, final, strict=True)
                for x, y in zip(a[:3], b[:3]))
    ok = all(math.isfinite(x) for p in final for x in p) and drift < 1e-3
    print(path.parent.name, len(initial), 'parts drift_m=%.2e' % drift, 'OK' if ok else 'FAIL', flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs='+', help='pile directories or a directory containing them')
    args = parser.parse_args()
    paths = [p for r in args.roots for p in ([r / 'pile.json'] if (r / 'pile.json').is_file()
                                             else sorted(r.glob('pile_*/pile.json')))]
    if not paths:
        parser.error('no pile.json files found')
    bad = [str(path) for path in paths if not verify(path)]
    print(json.dumps({'piles': len(paths), 'failed': bad}))
    return bool(bad)


if __name__ == '__main__':
    raise SystemExit(main())
