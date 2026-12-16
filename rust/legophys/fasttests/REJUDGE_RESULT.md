# Paired re-judge result (52 failed end states, 7 builds)

Method: REJUDGE.md. 52 failed end states exported from 4 check80 runs (v069 eb43428, b4b480c1, b72bea2,
b991f279), each rebuilt cold (poses + velocities) on every build, 2 s; a state fails on a build if any body
moves > 0.1 mm in the 2nd second or overlap > 1 mm at the end. Oracle: Lego-scale Rapier, Coulomb friction,
default geometry resolution (tube faceting biases Rapier LOW for rolling tubes, so "engine" may be slightly
over-counted; hi-res tube pass not yet run).

engine   = fails cold on this build AND Rapier-Coulomb holds the same worst body (< max(0.1, 0.5 x legophys) mm)
physical = fails cold AND Rapier also moves that body comparably

| build | cold fails / 52 | engine | physical | overlap > 1 mm |
|---|---|---|---|---|
| v069 (0.6.9) | 34 | 15 | 19 | 7 |
| b4b480c1 | 26 | 8 | 18 | 1 |
| b72bea2 | 20 | 5 | 15 | 1 |
| b991f279 | 23 | 8 | 15 | 1 |
| c0611c | 23 | 8 | 15 | 1 |
| d0611 (d909516) | 18 | 4 | 14 | 1 |
| **af166cc (0.6.11 release)** | **18** | **4** | **14** | **1** |

* af166cc vs 0.6.9 on the same states: cold fails 34 -> 18, engine-attributable 15 -> 4, overlaps > 1 mm 7 -> 1.
  af166cc == d0611 on every count.
* 13 / 52 states fail on NO build when rebuilt cold: their failure needs the warm history (trajectory/warm-only);
  these cannot be judged by cold replay and are not counted against any build.
* Cross table (rows = run the state came from, cols = build it fails on cold):

| origin \ build | af166cc | b4b480c1 | b72bea2 | b991f279 | c0611c | d0611 | v069 |
|---|---|---|---|---|---|---|---|
| b4b480c1 (16 states) | 4 | 6 | 4 | 5 | 5 | 4 | 10 |
| b72bea2 (12) | 7 | 10 | 9 | 8 | 8 | 7 | 10 |
| b991f279 (10) | 5 | 7 | 5 | 6 | 6 | 5 | 8 |
| v069 (14) | 2 | 3 | 2 | 4 | 4 | 2 | 6 |

Files: outputs/physics-fasttests-001/rejudge/{eval_*.jsonl, oracle.jsonl, report.jsonl, states/}.
