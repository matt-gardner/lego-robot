"""Compare solved manifold witnesses on consecutive --audit ticks."""
import argparse
from collections import defaultdict
from math import dist


def report(path, body, start, stop):
    last = {}
    stats = defaultdict(lambda: [0, 0, 0, 0, 0, 0, float("inf"), -float("inf")])
    warm = {}
    with open(path) as stream:
        for line in stream:
            if not line.startswith(("row ", "warm ")):
                continue
            fields = line.split()
            step, a, b, i, j = map(int, fields[1:6])
            if not start <= step < stop or body not in (a, b):
                continue
            key = a, b, i, j
            ids = fields[6:8]
            p = tuple(map(float, fields[8:14]))
            if fields[0] == "warm":
                warm[step, key, p] = float(fields[14])
                continue
            prev = last.get((step - 1, key), [])
            last.setdefault((step, key), []).append((ids, p))
            if float(fields[14]) < 1e-6:
                continue
            s = stats[key]
            s[0] += 1
            s[1] += "PackedFeatureId(0)" in ids
            s[2] += any(ids == old for old, _ in prev)
            s[3] += any(max(dist(p[:3], q[:3]), dist(p[3:], q[3:])) < 0.05 for _, q in prev)
            s[4] += abs(p[5] + 1.6) < 0.05
            s[5] += warm[step, key, p] > 1e-6
            s[6] = min(s[6], p[5])
            s[7] = max(s[7], p[5])
    print("pair/subshapes loaded unknown same_ID nearby near_roof_seam warm min_z max_z")
    for key, row in sorted(stats.items()):
        print(key, *row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("body", type=int)
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    report(**vars(parser.parse_args()))
