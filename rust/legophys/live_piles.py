"""Live 20-seed pile batch only (same generator/list/CLI as accept_065), for
cross-version comparisons. usage: live_piles.py PKG OUT [workers]"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
pkg, out = sys.argv[1], Path(sys.argv[2]); workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
out.mkdir(parents=True, exist_ok=False)
gen = '/mnt/dockyard/lego-robot-data/outputs/pile-generator-001/build_large_catalog_piles.py'
import os
lst = os.environ.get('PILE_LIST', '/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v12.json')
def one(seed):
    d = out / f'seed{seed:02d}'; d.mkdir()
    r = subprocess.run([sys.executable, gen, '--eligible', lst, '--output', str(d), '--piles', '1', '--max-attempts', '1',
                        '--seed', str(seed), '--settle-s', '20', '--engine-override', '--status', 'live_piles compare'],
                       env={'PYTHONPATH': pkg, 'PATH': '/usr/bin:/bin'}, capture_output=True, text=True, timeout=7200)
    (d / 'generator.log').write_text(r.stdout + r.stderr)
    rows = (d / 'attempts.jsonl').read_text().splitlines() if (d / 'attempts.jsonl').exists() else []
    row = json.loads(rows[-1]) if rows else {}
    return dict(seed=seed, rc=r.returncode, passed=row.get('passed'), error=row.get('error'), checks=row.get('checks'),
                deepest_overlap_mm=row.get('deepest_overlap_mm'), parts=row.get('parts'), wall_s=row.get('wall_s'), simulated_s=row.get('simulated_s'))
with ThreadPoolExecutor(workers) as ex:
    res = list(ex.map(one, range((int(sys.argv[5]) if len(sys.argv) > 5 else 1), (int(sys.argv[4]) if len(sys.argv) > 4 else 20) + 1)))
(out / 'SUMMARY.json').write_text(json.dumps(res, indent=1) + '\n')
print('passed', sum(bool(r['passed']) for r in res), 'of', len(res))
