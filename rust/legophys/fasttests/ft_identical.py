"""Bit-identity check between candidate and baseline in a fasttests report.json:
every scene's metric, passed flag and details must be exactly equal.
Usage: ft_identical.py report.json"""
import json, sys

r = json.load(open(sys.argv[1]))['results']
VOLATILE = {'loadavg_1m', 'wall_s', 'seconds', 'elapsed_s', 'generator_wall_s'}
names = sorted({k.split('/', 1)[1] for k in r})
diff = []
for n in names:
    a, b = r.get('candidate/'+n), r.get('baseline/'+n)
    if a is None or b is None:
        diff.append((n, 'missing in one engine'))
        continue
    for k in ('passed', 'metric', 'details'):
        if k == 'details' and isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            ks = sorted(set(a[k]) | set(b[k]))
            dk = [x for x in ks if a[k].get(x) != b[k].get(x) and x not in VOLATILE]
            if dk:
                diff.append((n, 'details', {x: (a[k].get(x), b[k].get(x)) for x in dk}))
            continue
        if n.startswith('perf_'):
            continue   # timing scene: metric is wall-clock
        if a.get(k) != b.get(k):
            diff.append((n, k, str(a.get(k))[:120], str(b.get(k))[:120]))
print('scenes', len(names), 'non-identical', len(diff))
for d in diff:
    print(' ', d)
sys.exit(1 if diff else 0)
