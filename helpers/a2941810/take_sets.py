"""Runs the loader over the planner helpers' sets, in a scratch data folder of links. Nothing is written beside the sets or the live data."""
import json, os, sys, time, resource, numpy as np
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, '/Users/matt/lego-robot-sft-next/src')
from so101.corrections import CorrectionWindows, open_main, publish_corrections
from so101.control_model.rolling_resident import Snapshot
D = Path(os.environ['LEGO_ROOT'])/'data'; P = Path('/Users/matt/data/dockyard/lego-planner-takeover'); T = Path('/tmp/take-sets/data'); (T/'corrections').mkdir(parents=True, exist_ok=True)
for n in ('piles', 'robot', 'catalog', 'engine', '.rust-pile-flat-index.json'):
    if not (T/n).is_symlink(): (T/n).symlink_to(D/n)
main = open_main(D); out = {}
for path in sys.argv[1:]:
    name = path.replace('/', '-'); began = time.time(); home = T/'corrections'/name; home.mkdir(exist_ok=True); link = home/'trajectories'
    if not link.is_symlink(): link.symlink_to(P/path/'trajectories')
    evaluation = 'EVALUATION' in name or 'evaluation' in name; view, skipped = publish_corrections(home, main, evaluation=evaluation); r = view.report; c = r['corrections']
    print(f'\n== {name}: used {len(c)}, refused {len(skipped)}, {time.time() - began:.0f} s', dict(Counter(skipped.values())), flush=True)
    for k, v in list(skipped.items())[:12]: print('   refused', k, '|', v)
    print('   moments', dict(Counter(v['moment'] for v in c.values())), '| commands', dict(Counter(v['command'] for v in r['recordings'].values())), '| attempts', len({v['attempt'] for v in c.values()}), 'piles', len({v['pile_sha256'] for v in r['recordings'].values()}), '| windows left out for a jump', sum(r['jumping_windows'].values()), 'in', len(r['jumping_windows']))
    s = Snapshot(home/'sft'); w = CorrectionWindows(s, seed=1); sizes = Counter(len(v) for v in w.states.values()); alone = sum(1 for v in c.values() if v['same_state']) - sum(k * n for k, n in sizes.items())
    print('   windows', len(s.data), '| states with n targets whose window begins at the decision', dict(sorted(sizes.items())), '| members of a state without such a window', alone)
    keys = [k for _ in range(200) for k in w.draw(8)]; per = Counter(w.where[k] for k in keys); together = np.mean([sum(w.state_of.get(k) is not None for k in w.draw(8)) for _ in range(100)])
    print('   drawn', {k: f'{v / len(keys):.0%}' for k, v in per.items()}, f'| of 8 windows {together:.1f} belong to a state at its decision', flush=True)
    by = defaultdict(Counter); com = {v['recording_sha256']: v['command'] for v in r['recordings'].values()}
    for k in s.data: by[com[k.split(':')[0]]][w.where[k]] += 1
    print('   windows by command', {k: dict(v) for k, v in by.items()}); held = {e['pile_sha256'] for e in main.report['reserved_entries']} | set(main.report.get('validation_piles', {}).values()); print('   piles shared with validation or reserved:', len(held & {v['pile_sha256'] for v in r['recordings'].values()}), '| states whose targets differ in command or goal too', sum(len({(com[k.split(':')[0]]) for k in v}) > 1 for v in w.states.values()), flush=True)
    out[name] = dict(used=len(c), refused=skipped)
Path('take_sets.json').write_text(json.dumps(out, indent=1)); print('peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
