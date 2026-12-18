"""Concatenate pp_render raw dirs (same size) into one raw dir for a multi-pick clip; phases are prefixed 'pick k:'
and times continue. The bottom-line result shown by pp_apng is the LAST pick's. usage: concat_raw.py OUT RAW1 RAW2 ..."""
import json, os, shutil, sys
out, srcs = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
metas = [json.load(open(os.path.join(s, "meta.json"))) for s in srcs]
with open(os.path.join(out, "frames.rgb"), "wb") as fo:
    for s in srcs:
        with open(os.path.join(s, "frames.rgb"), "rb") as fi:
            shutil.copyfileobj(fi, fo)
t0, times, phases = 0.0, [], []
for k, m in enumerate(metas):
    times += [t0 + t for t in m["times_s"]]; phases += [f"pick {k + 1}: {p}" for p in m["phases"]]
    t0 = times[-1] + 1 / 30
m = dict(metas[-1]); m.update(T=len(times), times_s=times, phases=phases)
m["result"] = dict(m["result"]); m["result"]["part"] = " then ".join(x["result"]["part"] for x in metas)
json.dump(m, open(os.path.join(out, "meta.json"), "w"))
print(out, len(times), "frames")
