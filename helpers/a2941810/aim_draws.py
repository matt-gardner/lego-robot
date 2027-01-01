"""How often has each aiming lesson of 05e6eddd (place-aim-*) been drawn? Writes $LEGO_PLANNER/results/aim-draws.json. usage: aim_draws.py"""
import collections, json, os
O, P = os.environ['LEGO_ROOT'] + '/outputs/loop-1/', os.environ['LEGO_PLANNER'] + '/'
s = json.load(open(O + 'fresh.json'))
aim = {r['trajectory']: r['kind'] for r in map(json.loads, open(P + 'loop/answered-held.jsonl')) if 'place-aim' in json.dumps(r)}
n = {a['trajectory']: s['drawn'].get(i, 0) for i, a in s['about'].items() if a['trajectory'] in aim}
step = json.loads(open(O + 'log.jsonl').read().splitlines()[-1])['step']
json.dump(dict(step=step, drawn=n), open(P + 'results/aim-draws.json', 'w'))
print('step', step, 'lessons', len(n), 'draws', sum(n.values()), 'spread', sorted(collections.Counter(n.values()).items()))
for k in sorted(set(aim.values())):
    v = [n[t] for t in n if aim[t] == k]
    print(k, len(v), 'mean', round(sum(v) / len(v), 2))
