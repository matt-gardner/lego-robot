"""Diff robot-only 8+8 guard outputs (jsonl, f64 as 16-hex-digit bit strings) against the golden."""
import json, struct, sys
a = [json.loads(l) for l in open(sys.argv[1])]
b = [json.loads(l) for l in open(sys.argv[2])]
print("lines", len(a), len(b))


def val(x):
    if isinstance(x, str) and len(x) == 16:
        try:
            return struct.unpack(">d", bytes.fromhex(x))[0]
        except ValueError:
            return x
    return x


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, val(x)


worst = {}
for i, (x, y) in enumerate(zip(a, b)):
    fx, fy = dict(flat(x)), dict(flat(y))
    n = 0
    for k in fx.keys() | fy.keys():
        u, v = fx.get(k), fy.get(k)
        if u == v:
            continue
        n += 1
        top = k.split("[")[0]
        if isinstance(u, float) and isinstance(v, float):
            worst[top] = max(worst.get(top, 0.0), abs(u - v))
        else:
            worst[k] = f"{u!r} vs {v!r}"[:80]
    print(f"line {i}: {n} differing fields")
print("max |diff| per field:", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in worst.items()})
