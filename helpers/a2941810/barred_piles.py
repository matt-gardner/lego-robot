"""The piles no training answer may come from, by name: held out, validation, upcoming, reserved (by content hash, for every pile the turn sets hold), everything that has judged weights, all EVALUATION-ONLY sets, the fixed short play. CPU.
usage: barred_piles.py SET... (below data/corrections)       -> barred-piles.json, read by fast_mix2.py"""
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.sft_view import SftView, current, upcoming_piles

W, D, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
report, upcoming = SftView(D / 'sft/revisions' / current(D / 'sft')).report, upcoming_piles(D / 'sft')
held = {report['segments'][k]['trajectory'] for k in report['validation_segments']}
lists = dict(held={n.split('/')[0] for n in held}, validation=set(report['validation_piles']), upcoming=set(upcoming),
             judged={json.loads(line)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for line in open(f)},
             evaluation_only={f.name for g in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*') for f in P.glob(f'{g}/trajectories/pile_*')} | {r['pile'] for r in json.loads((P / 'results/turn-data/taught-rows-evaluation-only.json').read_text())},
             probes=set(json.loads((P / 'results/unused-piles/probe.json').read_text())),  # 20 piles nobody uses for starts or teaching (05e6eddd, Dec 29): only ever asked.
             short_play=set(json.loads((P / 'results/turn-data/guard-piles-short-60.json').read_text())['piles']))
shas = {r['pile_sha256'] for r in report['reserved_entries']} | {r['pile_sha256'] for r in report['recordings'].values() if r['trajectory'] in held} | set(report['validation_piles'].values()) | set(upcoming.values())
checked, by_hash = {}, set()
for name in sys.argv[1:]:
    for folder in sorted((D / 'corrections' / name / 'trajectories').glob('pile_*')):
        for file in list(folder.glob('*/trajectory.json'))[:1]:
            doc = json.loads(file.read_text())
            checked[doc['pile_id']] = doc['pile_sha256']
            if doc['pile_sha256'] in shas:
                by_hash.add(doc['pile_id'])
lists['reserved, by hash'] = by_hash
audited = SftView(D / 'sft-audited-20261226/revisions' / current(D / 'sft-audited-20261226')).report  # The ordinary recordings (ordinary_turning.py): each with its hash.
for row in audited['recordings'].values():
    pile = row['trajectory'].split('/')[0]
    assert checked.setdefault(pile, row['pile_sha256']) == row['pile_sha256'], pile
    if row['pile_sha256'] in shas:
        by_hash.add(pile)
barred = set().union(*lists.values())
(W / 'barred-piles.json').write_text(json.dumps(dict(barred=sorted(barred), checked=sorted(checked), sizes={k: len(v) for k, v in lists.items()})))
print({k: len(v) for k, v in lists.items()}, '| barred', len(barred), '| hashes looked at for', len(checked), 'piles')
