"""One line an update of grpo-2, of the old trainer's log and the new one's. usage: grpo2_show.py [FROM]"""
import json
import os
from pathlib import Path
import sys

low = int(sys.argv[1]) if sys.argv[1:] else 6
for line in (Path(os.environ.get('LEGO_ROOT', '/Volumes/App Storage/lego-robot/data')) / 'outputs/grpo-2/log.jsonl').read_text().splitlines():
    r = json.loads(line)
    if r['update'] < low:
        continue
    p, passes, left = r.get('panel_mean') or {}, r.get('passes', []), r.get('left_out', [])
    lost = len(r.get('withdrawn') or []) + sum((r.get('lost') or {}).values())
    print(r['update'], r['at'], f"{r['update_s'] / 60:.1f} min: play {r['collect_s']:.0f} learn {r['learn_s']:.0f} save {r['saving_s']:.0f} s | {r['success']['all']}, errors {lost} | {r['kinds']} | change {r.get('change_mean', 0):.3f} outside {r.get('ratio_outside_clip', 0):.1%} passes {len(passes)} back {sum(x['taken_back'] for x in passes)} rate {r['learning_rate']:.3g} -> {r.get('next_learning_rate', 0):.3g}",
          f"| applied {r.get('applied')} {r.get('why', '')} left out {len(left)} {left[:3]} | way for Matt {r.get('gave_way_s', r.get('made_way_for_matt_s'))} s | {r['footprint_gb']} GB", f"| closes {p['closes_on_time']} turn {p['turn_share']}" if p else '',
          f"| level {(r.get('tasks') or {}).get('level')} MOVED {(r.get('tasks') or {}).get('moved')}" if (r.get('tasks') or {}).get('level') else '')
