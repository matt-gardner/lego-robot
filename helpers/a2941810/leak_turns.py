"""Does the trainer's own selection draw anything from an evaluation-only recording or pile, or from a guard pile? CPU. Same environment as the training (MORE_TURNS, NEAR, SMALL)."""
import json
import os
import sys

os.environ['DRY'] = '1'
import fast_mix2 as f

pairs, only, tests, near, small = f.turn_rows()
learn = [r for own in pairs + only + small for side in own for r in side] + near
told = json.loads((f.P / 'results/turn-data/taught-rows-evaluation-only.json').read_text())
words = json.dumps(told)
guard = set(json.loads((f.P / 'results/turn-data/guard-piles-short-60.json').read_text())['piles'])
bad = {r['id'] for r in learn if r['id'] in words}
piles = {r['pile'] for r in learn if f'"{r["pile"]}"' in words or f'"{r["pile"]}/' in words}
seen = {r['id'] for own in tests.values() for scene in own for r in scene if r['id'] in words}
print('drawn from', len(learn), 'answers | evaluation-only recordings among them', len(bad), '| on their piles', len(piles), sorted(piles)[:5], '| on guard piles', sum(r['pile'] in guard for r in learn), '| evaluation-only ones only ASKED as a guard', len(seen))
print('keys of the list', list(told)[:8], '| ids of the whole file found in it', sum(r['id'] in words for r in f.pickle.loads(open('lie-probe.pkl', 'rb').read())))
sys.exit(bool(bad or piles))
