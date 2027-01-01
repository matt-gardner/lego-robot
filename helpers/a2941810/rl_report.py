"""State of an RL run: rl_report.py OUTPUT/training [--each]. One line per block of five updates (or per update), evaluations with paired changes since update 0, and anything that needs attention."""
import collections, json, sys
from pathlib import Path
import numpy as np
O = Path(sys.argv[1]); n = 1 if '--each' in sys.argv else 5; read = lambda f: [json.loads(l) for l in (O/f).read_text().splitlines()] if (O/f).exists() else []
log, ev = read('log.jsonl'), read('evaluations.jsonl'); steps = [r for r in log if 'collect_s' in r]
mean = lambda rows, k: float(np.mean([r[k] for r in rows if r.get(k) is not None])) if any(r.get(k) is not None for r in rows) else float('nan')
for r in log:
    if 'ended' in r or 'started' in r: print({k: v for k, v in r.items() if k in ('started', 'ended', 'why', 'update', 'first', 'fingerprint')})
    if r.get('rates'): print('rates', [(x['learning_rate'], round(x['change_mean'], 3), round(x['ratio_outside_clip'], 2)) for x in r['rates']])
for a in range(0, len(steps), n):
    x = steps[a:a + n]; by, of = collections.Counter(), collections.Counter()
    for r in x:
        for place, (s, m) in r['successes'].items(): by[place] += s; of[place] += m
    print(f"{x[0]['update']:3}-{x[-1]['update']:<3} front {list(x[-1]['fronts'].values())[0]} | " + ' '.join(f'{p} {by[p]}/{of[p]}' for p in sorted(of)) + f" | mixed {mean(x, 'mixed'):.1f} | s: collect {mean(x, 'collect_s'):.0f} gradient {mean(x, 'gradient_s'):.0f} sft {mean(x, 'sft_s'):.0f} step {mean(x, 'step_and_replay_s'):.0f} | {mean(x, 'episodes_an_hour'):.0f}/h | rate {x[-1].get('next_learning_rate', 0):.1e} change {mean(x, 'change_mean'):.3f} outside {mean(x, 'ratio_outside_clip'):.2f} | undone {sum(r['undone'] for r in x)} errors {sum(r['errors'] for r in x)} oom {sum(r.get('memory_errors', 0) for r in x)} | gpu {max(r.get('memory_gb', 0) for r in x):.0f} GB, least free {min(min(r['least_available_gb'].values()) for r in x):.0f} | sft loss {mean(x, 'sft_loss'):.3f}" + (f" | length: groups {sum(r['length_groups'] for r in x)} of {sum(r['all_success'] for r in x)}, time ratio {mean(x, 'all_success_time_ratio'):.2f}, size to success part {mean(x, 'length_share'):.3f}, of total {100 * mean(x, 'length_of_total'):.1f}%" if all('length_groups' in r for r in x) else ''))
def rates(e):
    out = collections.defaultdict(list)
    for start, ok in e.get('each', {}).values():
        if ok is not None: out[start].append(ok)
    return out
rng = np.random.default_rng(0)
for e in ev:
    print(f"\nafter {e['update']}: SFT error {e['sft_error']:.2f} deg", {k: round(v, 2) for k, v in e['sft_error_by_command'].items()}, '| front', e['front'], '| refused', e.get('refused')); [print(f"   {k:38} {v['successes']}/{v['episodes']}" + (f" ({v['errors']} errors)" if v['errors'] else '')) for k, v in e.get('counts', {}).items()]
    if e is not ev[0] and e.get('each'):
        a, b = rates(ev[0]), rates(e); by = collections.defaultdict(list)
        for s in set(a) & set(b): by[s.split('-grasp-')[0]].append(np.mean(b[s]) - np.mean(a[s]))
        d = np.array([np.mean(v) for v in by.values()]); m = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        print(f'   change since the start {100 * d.mean():+.1f} points, 95% {100 * np.percentile(m, 2.5):+.1f} to {100 * np.percentile(m, 97.5):+.1f} over {len(d)} recordings')
