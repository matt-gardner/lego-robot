"""Sum STICKSTAGE lines of a stage_run.py stderr file. usage: stage_sum.py ERR"""
import re, sys
tot = dict(calls=0, total=0., ccp=0., exact=0., ds=0., n_exact=0., n_ds=0., n_starts=0., islands=0., rej=0.)
tick = 0.
for line in open(sys.argv[1]):
    if line.startswith("TICKWALL"):
        tick += float(line.split()[2])
    elif line.startswith("STICKSTAGE"):
        f = line.split()
        d = dict(zip(f[1::2], f[2::2]))
        tot["calls"] += 1
        tot["total"] += float(d["total_ms"]); tot["ccp"] += float(d["ccp_ms"]); tot["exact"] += float(d["exact_ms"])
        tot["ds"] += float(d["ds_ms"]); tot["n_exact"] += float(d["n_exact"]); tot["n_ds"] += float(d["n_ds"])
        tot["n_starts"] += float(d["n_starts"]); tot["islands"] += float(d["islands"]); tot["rej"] += float(d["rejected"])
T = tick * 1e3
print(f"tick wall {T/1e3:.1f} s; stick_first {tot['total']/1e3:.1f} s ({tot['total']/max(T,1e-9)*100:.0f}%): "
      f"iterative CCP {tot['ccp']/1e3:.1f} s, exact first {tot['exact']/1e3:.1f} s ({tot['n_exact']:.0f} solves, "
      f"{tot['exact']/max(tot['n_exact'],1):.1f} ms each), de Saxce {tot['ds']/1e3:.1f} s ({tot['n_ds']:.0f} solves, "
      f"{tot['n_starts']:.0f} iterated starts); calls {tot['calls']}, islands {tot['islands']:.0f}, rejected {tot['rej']:.0f}")
