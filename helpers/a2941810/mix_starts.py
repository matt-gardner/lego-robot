"""One list out of all: of every 16 tasks 9 grasps, 3 places, 3 pushes, 1 view; 12 of 16 in piles of 40 and more. -> rl-starts-mixed.json"""
import json, os
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path

from rl_tasks import group_of
P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
old, many = json.loads(Path('rl-starts-2821.json').read_text()), json.loads((P / 'rl-starts/STARTS-many.json').read_text())
state = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/rl-sft-1/used.json').read_text()) if (Path(os.environ['LEGO_ROOT']) / 'outputs/rl-sft-1/used.json').exists() else {}
key = lambda r: (r['trajectory'].split('/')[0], r['command'], r['target'])
size = lambda r: '80+' if r['pieces'] >= 80 else '40-79' if r['pieces'] >= 40 else '<40'
unused = [r for f in ('STARTS-4.json', 'STARTS-5.json', 'STARTS-6.json') for r in json.loads((P / 'rl-starts-1' / f).read_text())]  # Tasks on piles never practised on; first of their kind.
old = unused + old
teaches_nothing = lambda r: int(sha256(r['trajectory'].split('/')[0].encode()).hexdigest(), 16) % 5 == 0 or r['trajectory'].split('/')[0] in barred  # Ask-only piles: RL on them would teach too.
barred = set(json.loads(Path('barred-piles.json').read_text())['barred'])
print('left out, ask-only or barred:', [r['name'] for r in old + many if teaches_nothing(r)])
old, many = ([r for r in rows if not teaches_nothing(r)] for rows in (old, many))
double, drop = {key(r): r['name'] for r in old} , set()
for k, r in enumerate([r for r in many if key(r) in double]):  # The same piece to place, from before the grasp and in the hand: one of the two.
    drop.add(r['name'] if k % 2 else double[key(r)])
pools = {}
for r in old + many:
    if r['name'] not in drop:
        pools.setdefault((r['command'], size(r)), deque()).append(r)
print({' '.join(k): len(v) for k, v in pools.items()}, 'left out as doubles', len(drop))
for k in pools:  # Places of both kinds by turns.
    if k[0] == 'place':
        own, hand = [r for r in pools[k] if r['late']['phase'] == 'close'], [r for r in pools[k] if r['late']['phase'] != 'close']
        n = max(len(own), len(hand))
        pools[k] = deque(r for i in range(n) for part in (hand, own) for r in part[i:i + 1])
right = json.loads((P / 'rl-starts-1/GOALS-fixed.json').read_text())  # Goals of older recordings as load_trajectory gives them. Only for the log and the planner: play takes the goal from the recording.
for r in old:
    if r['name'] in right:
        r['goal'] = right[r['name']]
finish = [r for r in json.loads((P / 'rl-starts/STARTS-push-finish.json').read_text()) if r['before_s'] <= 12 and not teaches_nothing(r) and r['name'] not in ('rlf-0043', 'rlf-0190', 'rlf-0249')]  # Those three: the hand hides the piece completely in the first picture (05e6eddd, Dec 29).  # In the middle of a push; the longest would take half a minute a try.
print('push finishes', len(finish), Counter(map(size, finish)))
for r in finish:
    pools.setdefault(('finish', size(r)), deque()).append(r)
G, L, S, B = 'grasp', 'place', 'push', '80+'
M, K = '40-79', '<40'
F = 'finish'  # Of 20 tasks 11 grasps, 4 places, 2 whole pushes and 2 from their middle, 1 view; None: the sizes by turns.
turn = [(G, B), (S, M), (G, M), (L, B), (G, K), (G, M), (F, None), (G, B), (L, M), (G, M), ('view', None), (G, B), (S, None), (L, K), (G, M), (G, B), (F, None), (L, None), (G, K), (G, M)]
out, n = [], Counter()
while any(pools.values()):
    for command, which in turn:
        if which is None:
            which, n[command] = (B, M, M, K)[n[command] % 4] if command == 'view' else (B, M, B, K)[n[command] % 4], n[command] + 1
        for other in dict.fromkeys((which, M, B, K)):  # An empty pool gives its place to another size of the same command.
            if pools.get((command, other)):
                out.append(pools[command, other].popleft())
                break
assert len({r['name'] for r in out}) == len(out) == len(old) + len(many) + len(finish) - len(drop)
Path('rl-starts-mixed.json').write_text(json.dumps(out))
print(len(out), 'first 200', Counter(map(group_of, out[:200])), '40+', sum(r['pieces'] >= 40 for r in out[:200]) / 200)
